"""Non-sensitive health measurements for the local defense dashboard."""

import asyncio
import fcntl
import socket
import struct
from pathlib import Path
from time import monotonic
from typing import Any

_cache: dict[str, Any] = {}
_lock = asyncio.Lock()


def loopback_only() -> bool:
    """Confirm loopback is up and no other interface has a usable route."""
    try:
        interfaces = {name for _, name in socket.if_nameindex()}
        if not interfaces or "lo" not in interfaces:
            return False
        # Query the process namespace directly, even if sysfs shows the host.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as handle:
            for name in interfaces:
                request = struct.pack("16s24x", name.encode())
                info = fcntl.ioctl(handle, 0x8913, request)
                enabled = struct.unpack_from("H", info, 16)[0] & 1
                if bool(enabled) != (name == "lo"):
                    return False
        ipv4 = Path("/proc/net/route").read_text().splitlines()[1:]
        ipv6 = Path("/proc/net/ipv6_route")
        return not any(line.split()[0] != "lo" for line in ipv4) and (
            not ipv6.exists()
            or not any(
                line.split()[-1] != "lo" for line in ipv6.read_text().splitlines()
            )
        )
    except (OSError, IndexError, ValueError):
        return False


async def devices() -> list[dict[str, Any]]:
    """Return physical GPU utilization via nvidia-smi with a bounded timeout."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), 2)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return []
        result = []
        for line in output.decode().splitlines():
            index, name, used, total, load = (
                value.strip() for value in line.split(",")
            )
            result.append(
                dict(
                    index=int(index),
                    name=name,
                    used=int(used),
                    total=int(total),
                    load=int(load),
                )
            )
        return result
    except (OSError, ValueError):
        return []


async def inspect_services(health: dict[str, bool]) -> dict[str, Any]:
    """Combine independent model health with cached physical readings."""
    async with _lock:
        if not _cache or monotonic() - _cache["at"] >= 3:
            _cache.update(at=monotonic(), gpus=await devices())
        return dict(health=health, isolated=loopback_only(), gpus=_cache["gpus"])
