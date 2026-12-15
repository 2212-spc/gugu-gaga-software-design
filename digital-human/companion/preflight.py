"""Validate local inputs before starting the companion; never download files."""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path


def require_file(path: Path) -> None:
    """Reject missing, empty and Git LFS placeholder files."""
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"文件缺失或为空，检查 .env 或先下载模型：{path}")
    with path.open("rb") as stream:
        if stream.read(50).startswith(b"version https://git-lfs"):
            raise SystemExit(f"需要真实文件：{path}")


def check_model() -> None:
    """Validate the configured local chat service or its model shards."""
    if os.environ["LLM_MODE"] == "existing":
        import httpx

        port = int(os.environ["LLM_PORT"])
        response = httpx.get(
            f"http://127.0.0.1:{port}/v1/models", timeout=5, trust_env=False
        )
        response.raise_for_status()
        if os.environ["LLM_NAME"] not in {
            record["id"] for record in response.json()["data"]
        }:
            raise SystemExit("LLM_NAME 与本机 /v1/models 返回的模型名不一致")
        return
    folder = Path(os.environ["LLM_DIR"])
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require_file(folder / filename)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards:
            raise SystemExit("模型分片索引为空")
        for shard in shards:
            require_file(folder / shard)
    else:
        require_file(folder / "model.safetensors")
    subprocess.run([os.environ["LLM_PYTHON"], "-c", "import vllm, torch"], check=True)


def main() -> None:
    """Check GPU visibility, local assets, service ports and imports."""
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("请使用 Python 3.12")
    ports = [int(os.environ[name]) for name in ("WEB_PORT", "LLM_PORT", "VOICE_PORT")]
    if len(set(ports)) != 3 or not all(1024 <= port <= 65535 for port in ports):
        raise SystemExit("三个端口必须不同，并处于 1024 到 65535 之间")
    if os.environ["ISOLATE"] == "1":
        for command in ("ip", "unshare"):
            if not shutil.which(command):
                raise SystemExit(f"找不到隔离工具 {command}")
        subprocess.run(
            [
                "unshare",
                "--user",
                "--map-root-user",
                "--net",
                "ip",
                "link",
                "set",
                "lo",
                "up",
            ],
            check=True,
        )
    else:
        print("已显式关闭网络命名空间。服务只绑定本机，运行环境的外网隔离需另行确认。")
        # Do not attach to a different voice/model process already using the port.
        for port in ports[1 if os.environ["LLM_MODE"] == "managed" else 2 :]:
            with socket.create_server(("127.0.0.1", port)):
                pass
    visible = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    ).split()
    required = ["TTS_GPU"]
    if os.environ["LLM_MODE"] == "managed":
        required.append("LLM_GPU")
    for key in required:
        if os.environ[key] not in visible:
            raise SystemExit(f"{key} 不在可见设备中，当前 GPU 序号为 {visible}")
    for manifest, variable in [("tts", "TTS_DIR"), ("asr", "ASR_DIR")]:
        for line in Path(f"manifests/{manifest}.sha256").read_text().splitlines():
            require_file(Path(os.environ[variable]) / line.split()[1])
    for item in (
        "otter-context.wav",
        "calibration.npz",
        "public/index.html",
        "public/art/soft-eyes.png",
        "public/rig.js",
        "public/puff.wav",
    ):
        require_file(Path("companion") / item)
    check_model()
    import sherpa_onnx

    import companion.api

    if not (companion.api.app and sherpa_onnx.OfflineRecognizer):
        raise SystemExit("API 或 ASR 依赖加载失败")
    subprocess.run(
        [
            os.environ["VOICE_PYTHON"],
            "-c",
            "import companion.voice, torch; assert torch.cuda.is_available(), 'CUDA unavailable'",
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ["TTS_GPU"]},
        check=True,
    )
    print("本地模型目录、依赖及运行环境检查通过")


if __name__ == "__main__":
    main()
