#!/usr/bin/env bash
# Install into checkout-local environments, with shared wheel caching and no global changes.
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "请指定 Python 3.12"'
export UV_CACHE_DIR="$PWD/.tools/uv-cache" UV_PYTHON_DOWNLOADS=never
export UV_HTTP_TIMEOUT=180 UV_LINK_MODE=hardlink
if [[ -z "${UV_BIN:-}" ]]; then
    UV_BIN="$PWD/.tools/installer/bin/uv"
    if [[ ! -x "$UV_BIN" ]]; then
        "$PYTHON_BIN" -m venv .tools/installer
        .tools/installer/bin/python -m pip install 'uv==0.13.15'
    fi
fi
# The vLLM and speech engines use incompatible major versions of Transformers.
install_service() {
    local name="$1" executable=".venv-$1/bin/python"
    if [[ ! -x "$executable" ]]; then
        "$UV_BIN" venv --python "$PYTHON_BIN" ".venv-$name"
    fi
    "$UV_BIN" pip install --python "$executable" -r "requirements/$name.txt" -c "requirements/$name.lock"
    "$UV_BIN" pip check --python "$executable"
}
install_service api
install_service voice
if [[ "$LLM_MODE" == managed ]]; then install_service model; fi
printf '%s\n' '依赖安装完成。请配置本地模型并运行 bash start.sh check。'
