#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/linux/AI_infra/.ai_infra/bin/python}"

cd "${ROOT}"
MAX_JOBS="${MAX_JOBS:-1}" "${PYTHON}" setup.py build_ext --inplace

