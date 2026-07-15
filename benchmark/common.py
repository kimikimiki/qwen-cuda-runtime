"""Shared benchmark validation and result helpers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from statistics import mean, median


def assert_gpu_idle() -> None:
    """Abort if another compute process is using the benchmark GPU."""
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    if output:
        raise RuntimeError(f"GPU has active compute processes:\n{output}")


def synthetic_prompt(length: int, vocab_size: int = 151936) -> list[int]:
    """Create deterministic non-special token IDs shared by both runtimes."""
    return [100 + ((index * 104729) % (vocab_size - 1000)) for index in range(length)]


def summarize(samples: list[dict[str, float]], output_tokens: int) -> dict[str, float]:
    """Aggregate repeated synchronized measurements without hiding variance."""
    totals = [sample["total_seconds"] for sample in samples]
    return {
        "runs": len(samples),
        "mean_total_seconds": mean(totals),
        "median_total_seconds": median(totals),
        "min_total_seconds": min(totals),
        "max_total_seconds": max(totals),
        "output_tokens_per_second": output_tokens / median(totals),
    }


def write_result(result: dict, output_path: str | Path) -> None:
    """Write stable, human-readable JSON and echo one machine-readable final line."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, separators=(",", ":")))

