#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/env.sh"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HOME="$XDG_CACHE_HOME/huggingface" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
export NO_PROXY="localhost,127.0.0.1,::1" no_proxy="localhost,127.0.0.1,::1"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export TEST_PORT="$WEB_PORT"
if [[ ! -x "$API_PYTHON" ]]; then echo "请先运行 bash install.sh，或配置 API_PYTHON" >&2; exit 1; fi
run_control() {
    "$API_PYTHON" "$PWD/companion/watch.py" "$1"
}
case "${1:-start}" in
  start)
    if ! "$API_PYTHON" -c 'from companion.watch import supervise_pid; raise SystemExit(not supervise_pid())'; then
        "$API_PYTHON" -m companion.preflight
        run_control start
    fi
    deadline=$((SECONDS+START_TIMEOUT))
    until run_control verify >/dev/null 2>&1; do
        if (( SECONDS >= deadline )); then
            echo "启动超时，请检查 logs/。可用 bash start.sh stop 停止本目录的进程。" >&2
            run_control status
            exit 1
        fi
        sleep 2
    done
    run_control verify
    echo "栖光已就绪 http://127.0.0.1:$WEB_PORT/"
    ;;
  check) "$API_PYTHON" -m companion.preflight ;;
  stop|status|probe|verify) run_control "$1" ;;
  test)
    run_control verify
    for suite in safety phrases trace notebook exams presence defense; do
        "$API_PYTHON" -m "companion.qa.$suite"
    done
    "$API_PYTHON" -m companion.check
    "$VOICE_PYTHON" -m companion.qa.voice_retry
    ;;
  *) echo "用法：bash start.sh [start|check|status|verify|probe|test|stop]" >&2; exit 2 ;;
esac
