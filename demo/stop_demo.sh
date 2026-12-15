#!/bin/bash
set -euo pipefail
for pf in /tmp/demo_web.pid /tmp/demo_vllm.pid /tmp/demo_gpu1.pid /tmp/demo_v1.pid /tmp/demo_raw_qwen3.pid; do
  if [ -f "$pf" ]; then
    pid=$(cat "$pf" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pf"
  fi
done
pkill -9 -f uvicorn 2>/dev/null || true
pkill -9 -f "vllm serve" 2>/dev/null || true
pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
sleep 2
echo "Demo & all vLLM servers stopped."
