"""Launch and supervise the private companion stack in a loopback-only network."""

import contextlib
import fcntl
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

from companion.diagnostics import loopback_only

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = str(Path(__file__).resolve())
LOGS = ROOT / "logs"
PID_FILE = LOGS / "watch.pid"
HOST = "127.0.0.1"
PORT = int(os.getenv("WEB_PORT", "18644"))
MODEL_PORT = int(os.getenv("LLM_PORT", "8001"))
VOICE_PORT = int(os.getenv("VOICE_PORT", "18645"))
MANAGED = os.getenv("LLM_MODE", "managed") == "managed"
ISOLATE = os.getenv("ISOLATE", "1") == "1"
PYTHON = sys.executable
STOP = Event()


def query(port: int, path: str, timeout: float = 4) -> dict[str, Any]:
    """Read a loopback status object without proxies, failing closed on errors."""
    client = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        client.request("GET", path)
        response = client.getresponse()
        if response.status == 200:
            return json.loads(response.read())
    except (ValueError, OSError, http.client.HTTPException):
        pass
    finally:
        client.close()
    return {}


def listener(port: int) -> socket.socket:
    """Bind a local socket before changing networks, leaving no external listener."""
    return socket.create_server((HOST, port), backlog=96)


def supervise_pid() -> int:
    """Read and verify ownership of this installation's running supervisor."""
    try:
        number = int(PID_FILE.read_text())
        if number < 2:
            return 0
        parts = Path(f"/proc/{number}/cmdline").read_bytes().split(b"\0")
        if parts[1:3] == [os.fsencode(SCRIPT), b"inside"]:
            return number
    except (OSError, ValueError):
        pass
    return 0


def log(message: str) -> None:
    """Record service-level observations without user inputs or generated text."""
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def request_stop(_number: int, _frame: object) -> None:
    """Signal graceful termination to the supervisor loop."""
    STOP.set()


@dataclass
class Service:
    """Keep lifetime, backoff and ownership scoped to a single child group."""

    name: str
    command: list[str]
    port: int
    path: str
    inherited: tuple[int, ...] = ()
    child: subprocess.Popen[bytes] | None = None
    started: float = 0
    next_attempt: float = 0
    next_check: float = 0
    failures: int = 0
    restarts: int = 0
    ready: bool = False

    def launch(self) -> None:
        """Start a private child with separate logs and explicit file descriptors."""
        with (LOGS / f"{self.name}.log").open("ab") as output:
            self.child = subprocess.Popen(
                self.command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=self.inherited,
            )
        self.started = time.monotonic()
        self.next_check = self.started + 3
        self.failures = 0
        self.ready = False
        (LOGS / f"{self.name}.pid").write_text(str(self.child.pid))
        log(f"started {self.name} pid={self.child.pid}")

    def terminate(self) -> None:
        """Terminate only this supervisor's child group and reap its leader."""
        if not self.child:
            return
        child = self.child
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        self.child = None
        (LOGS / f"{self.name}.pid").unlink(missing_ok=True)

    def tick(self) -> None:
        """Restart exited children or repeatedly failed probes after warm-up."""
        now = time.monotonic()
        if not self.child:
            if now >= self.next_attempt:
                self.launch()
            return
        if self.child.poll() is None:
            if now < self.next_check:
                return
            self.next_check = now + (10 if self.ready else 5)
            status = query(self.port, self.path, 5)
            if status and (self.name != "voice" or status.get("locked")):
                if not self.ready:
                    log(f"{self.name} healthy in {now - self.started:.1f}s")
                self.ready = True
                self.failures = self.restarts = 0
                return
            self.failures += 1
            if (not self.ready and now - self.started < 240) or self.failures < 5:
                return
        self.terminate()
        self.restarts += 1
        delay = min(60, 2 ** min(self.restarts, 6))
        log(f"{self.name} unavailable, retry in {delay}s")
        self.next_attempt = time.monotonic() + delay


def serve(descriptor: int) -> None:
    """Use the inherited listener and an internal probe only in isolated mode."""
    import uvicorn

    if ISOLATE and not loopback_only():
        raise RuntimeError("API outside private network")
    config = uvicorn.Config(
        "companion.api:app",
        ws_max_size=1050000,
        access_log=False,
        proxy_headers=False,
        timeout_graceful_shutdown=6,
    )
    with contextlib.ExitStack() as stack:
        endpoints = [stack.enter_context(socket.socket(fileno=descriptor))]
        if ISOLATE:
            endpoints.append(stack.enter_context(listener(PORT)))
        uvicorn.Server(config).run(sockets=endpoints)


def inside(descriptor: int, probe: bool) -> None:
    """Run the configured local children and shut down only owned processes."""
    if ISOLATE:
        subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    if ISOLATE and not loopback_only():
        raise RuntimeError("Cannot verify loopback isolation")
    log(f"local mode, isolated={ISOLATE}, managed={MANAGED}")
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    services = [
        Service(
            "probe" if probe else "api",
            [PYTHON, SCRIPT, "api", str(descriptor)],
            PORT,
            "/health",
            (descriptor,),
        ),
    ]
    if not probe:
        if MANAGED:
            services.append(
                Service(
                    "model", ["bash", "companion/model.sh"], MODEL_PORT, "/v1/models"
                )
            )
        services.append(
            Service("voice", ["bash", "companion/voice.sh"], VOICE_PORT, "/health")
        )
        PID_FILE.write_text(str(os.getpid()))
    try:
        while not STOP.is_set():
            for service in services:
                service.tick()
            STOP.wait(0.5)
    finally:
        os.close(descriptor)
        for service in services:
            service.terminate()
        if not probe:
            PID_FILE.unlink(missing_ok=True)
        log("stopped")


def launch(probe: bool) -> None:
    """Pass a prebound host socket into a new, isolated network namespace."""
    if not probe and supervise_pid():
        print("Already running", supervise_pid())
        return
    with listener(0 if probe else PORT) as host_socket:
        port = host_socket.getsockname()[1]
        descriptor = host_socket.fileno()
        prefix = ["unshare", "--user", "--map-root-user", "--net"] if ISOLATE else []
        command = prefix + [
            PYTHON,
            SCRIPT,
            "inside",
            str(descriptor),
            "probe" if probe else "full",
        ]
        log_name = "probe-watch.log" if probe else "watch.log"
        with (LOGS / log_name).open("ab") as output:
            process = subprocess.Popen(
                command,
                pass_fds=(descriptor,),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
    if probe:
        try:
            for _ in range(16):
                if process.poll() is not None:
                    break
                status = query(port, "/api/diagnostics", 2)
                if (not ISOLATE or status.get("isolated")) and status.get(
                    "health", {}
                ).get("asr"):
                    print("API probe", status)
                    return
                time.sleep(0.5)
            raise RuntimeError(f"Probe failed, see {log_name}")
        finally:
            process.terminate()
            process.wait(timeout=25)
    for _ in range(40):
        if process.poll() is not None:
            break
        if supervise_pid() == process.pid:
            print("Starting private services", process.pid)
            return
        time.sleep(0.15)
    raise RuntimeError(f"Supervisor startup failed, see {log_name}")


def main() -> None:
    """Execute one control operation, serializing start/stop across terminals."""
    action = sys.argv[1]
    if action == "inside":
        inside(int(sys.argv[2]), sys.argv[3] == "probe")
        return
    if action == "api":
        serve(int(sys.argv[2]))
        return
    with (LOGS / "service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action in {"start", "probe"}:
            launch(action == "probe")
        elif action == "stop":
            pid = supervise_pid()
            if pid:
                os.kill(pid, signal.SIGTERM)
                for _ in range(120):
                    if not supervise_pid():
                        break
                    time.sleep(0.5)
                if supervise_pid():
                    raise RuntimeError("Shutdown has not completed")
            print("Stopped")
        elif action in {"status", "verify"}:
            pid = supervise_pid()
            status = query(PORT, "/api/diagnostics", 7)
            print(json.dumps(dict(pid=pid, **status), ensure_ascii=False))
            if action == "verify":
                health = status.get("health", {})
                required = ("llm", "tts", "asr", "expressive")
                if not (
                    pid
                    and (not ISOLATE or status.get("isolated"))
                    and status.get("gpus")
                    and all(health.get(key) for key in required)
                ):
                    raise SystemExit("Private stack not ready")


if __name__ == "__main__":
    main()
