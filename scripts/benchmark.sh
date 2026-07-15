#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/linux/AI_infra/.ai_infra/bin/python}"
MODEL="${MODEL:-/home/linux/AI_infra/models/Qwen3-0.6B}"

cd "${ROOT}"
PYTHONPATH="${ROOT}" "${PYTHON}" benchmark/benchmark_custom.py \
  --model "${MODEL}" --backend production --input-lengths 128 1024 \
  --output-length 128 --repeats 5
PYTHONPATH="${ROOT}" "${PYTHON}" benchmark/benchmark_vllm.py \
  --model "${MODEL}" --input-lengths 128 1024 --output-length 128 --repeats 3
PYTHONPATH="${ROOT}" "${PYTHON}" benchmark/compare.py

