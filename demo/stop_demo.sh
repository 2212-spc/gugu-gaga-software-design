#!/bin/bash
set -euo pipefail
for pf in /tmp/demo_web.pid /tmp/demo_vllm.pid; do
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
pkill -f "uvicorn demo.app:app" 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
sleep 1
echo "Demo & vLLM stopped."
