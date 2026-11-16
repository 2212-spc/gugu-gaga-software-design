#!/bin/bash
# participant/start.sh — official entry, unchanged contract: bash /root/participant/start.sh TEST_FILE RESULT_DIR
# Changes vs. official template (documented in 技术方案):
#   * backend fixed to vLLM (openai_compatible) — the official template already supports it
#   * VLLM_ARGS tuned for 2x4090-24G: TP=2, bounded max-model-len, prefix caching, our own greedy generation config
set -euo pipefail

# 启动虚拟环境conda_env, 名称固定，不要修改
source activate conda_env 2>/dev/null \
  || source /opt/conda/bin/activate conda_env 2>/dev/null \
  || export PATH="/opt/conda/envs/conda_env/bin:$PATH"   # team addition: also works when /opt/conda/bin is not on PATH (non-login shells)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="$SCRIPT_DIR/configs/inference_config.json"

HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
API_KEY="${VLLM_API_KEY:-}"
START_TIMEOUT="${VLLM_START_TIMEOUT:-900}"
PYTHON_CMD="${PYTHON_BIN:-python3}"
VLLM_BIN="${VLLM_BIN:-vllm}"
TP_SIZE="${EC_TP_SIZE:-2}"
# Default = online FP8 (W8A8 CUTLASS on RTX 4090): measured on the official 2x4090 instance, quality-neutral
# on 757 held-out samples (same emotion hits 603/603, profile 1625 vs 1627, ROUGE-L 0.323 vs 0.318) and
# -24% average latency vs BF16.  Set EC_QUANT= (empty) to fall back to BF16.
QUANT="${EC_QUANT-fp8}"
QUANT_ARGS=()
if [[ -n "$QUANT" ]]; then QUANT_ARGS=(--quantization "$QUANT"); fi
# TP=1 on a 24G card leaves ~4G for KV cache in BF16 -> cap the context; TP=2 (default) has ample room.
MAX_LEN="${EC_MAX_MODEL_LEN:-}"
if [[ -z "$MAX_LEN" ]]; then
  if [[ "$TP_SIZE" == "1" && -z "$QUANT" ]]; then MAX_LEN=16384; else MAX_LEN=32768; fi
fi
VLLM_ARGS=(--tensor-parallel-size "$TP_SIZE" --max-model-len "$MAX_LEN" --gpu-memory-utilization "${EC_GPU_UTIL:-0.90}"
           --enable-prefix-caching --generation-config vllm --max-num-seqs 16 ${QUANT_ARGS[@]+"${QUANT_ARGS[@]}"})

if [[ $# -ne 2 ]]; then
  echo "用法: $0 TEST_FILE RESULT_DIR" >&2
  exit 2
fi
TEST_FILE="$1"
RESULT_DIR="$2"
[[ -f "$TEST_FILE" && "$TEST_FILE" == *.jsonl ]] || { echo "ERROR: TEST_FILE 必须是存在的 .jsonl 文件: $TEST_FILE" >&2; exit 1; }
if [[ -e "$RESULT_DIR" && ! -d "$RESULT_DIR" ]]; then echo "ERROR: RESULT_DIR 已存在但不是目录: $RESULT_DIR" >&2; exit 1; fi

BACKEND="${EVALUATION_BACKEND:-}"
if [[ -z "$BACKEND" ]]; then
  BACKEND="$("$PYTHON_CMD" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("backend", "transformers"))' "$CONFIG_FILE")"
fi
if [[ "$BACKEND" == "transformers" ]]; then
  export EVALUATION_BACKEND="transformers"
  exec "$PYTHON_CMD" "$SCRIPT_DIR/run_inference.py" "$TEST_FILE" "$RESULT_DIR"
fi

CONFIG_MODEL_PATH="$("$PYTHON_CMD" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("model_path", ""))' "$CONFIG_FILE")"
MODEL_DIR="${VLLM_MODEL_DIR:-${EVALUATION_MODEL_PATH:-$CONFIG_MODEL_PATH}}"
if [[ -n "$MODEL_DIR" && "$MODEL_DIR" != /* ]]; then MODEL_DIR="$SCRIPT_DIR/$MODEL_DIR"; fi
MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-$(basename -- "$MODEL_DIR")}"
[[ -d "$MODEL_DIR" && -f "$MODEL_DIR/config.json" ]] || { echo "ERROR: 模型目录不存在: $MODEL_DIR" >&2; exit 1; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
BASE_URL="http://$HOST:$PORT/v1"
HEALTH_URL="http://$HOST:$PORT/health"
LOG_FILE="$(mktemp "${TMPDIR:-/tmp}/competition-vllm.XXXXXX.log")"
COMMAND=("$VLLM_BIN" serve "$MODEL_DIR" --host "$HOST" --port "$PORT" --served-model-name "$MODEL_NAME" "${VLLM_ARGS[@]}")
[[ -n "$API_KEY" ]] && COMMAND+=(--api-key "$API_KEY")

VLLM_PID=""
cleanup() { if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then kill "$VLLM_PID" 2>/dev/null || true; wait "$VLLM_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_ready() {
  READY=0
  for ((second = 0; second < START_TIMEOUT; second++)); do
    kill -0 "$VLLM_PID" 2>/dev/null || break
    if "$PYTHON_CMD" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2).read()' "$HEALTH_URL" >/dev/null 2>&1; then READY=1; break; fi
    sleep 1
  done
}

echo "启动 vLLM: $MODEL_DIR -> $BASE_URL (TP=$TP_SIZE)"
echo "vLLM 日志: $LOG_FILE"
"${COMMAND[@]}" >"$LOG_FILE" 2>&1 &
VLLM_PID=$!
wait_ready
if ((READY == 0)) && [[ "$TP_SIZE" != "1" ]]; then
  # team addition: if multi-GPU start-up fails (e.g. NCCL/shm issues on consumer cards), retry on one GPU
  echo "WARN: TP=$TP_SIZE 启动失败，回退到单卡 TP=1" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  cleanup
  FALLBACK_LEN="${EC_MAX_MODEL_LEN:-16384}"
  COMMAND=("$VLLM_BIN" serve "$MODEL_DIR" --host "$HOST" --port "$PORT" --served-model-name "$MODEL_NAME"
           --tensor-parallel-size 1 --max-model-len "$FALLBACK_LEN" --gpu-memory-utilization "${EC_GPU_UTIL:-0.90}"
           --enable-prefix-caching --generation-config vllm --max-num-seqs 16 ${QUANT_ARGS[@]+"${QUANT_ARGS[@]}"})
  [[ -n "$API_KEY" ]] && COMMAND+=(--api-key "$API_KEY")
  "${COMMAND[@]}" >>"$LOG_FILE" 2>&1 &
  VLLM_PID=$!
  wait_ready
fi
if ((READY == 0)); then echo "ERROR: vLLM 未能在 ${START_TIMEOUT}s 内就绪" >&2; tail -n 80 "$LOG_FILE" >&2 || true; exit 1; fi

echo "vLLM 已就绪，开始推理测试"
export EVALUATION_BACKEND="openai_compatible"
export EVALUATION_BASE_URL="$BASE_URL"
export EVALUATION_API_MODEL="$MODEL_NAME"
export EVALUATION_API_KEY="$API_KEY"
export EVALUATION_HARDWARE_LABEL="${EVALUATION_HARDWARE_LABEL:-$(hostname)}"
"$PYTHON_CMD" "$SCRIPT_DIR/run_inference.py" "$TEST_FILE" "$RESULT_DIR"
echo "测试完成: $RESULT_DIR"
echo "vLLM 日志: $LOG_FILE"
