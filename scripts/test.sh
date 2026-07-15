#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/linux/AI_infra/.ai_infra/bin/python}"

cd "${ROOT}"
PYTHONPATH="${ROOT}" "${PYTHON}" -m pytest tests -q

