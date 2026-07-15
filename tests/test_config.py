"""Fast CPU-only tests for checkpoint configuration parsing."""

from pathlib import Path

from qwen_cuda_runtime.config import QwenConfig


MODEL_PATH = Path("/home/linux/AI_infra/models/Qwen3-0.6B")


def test_local_qwen_config() -> None:
    """Confirm the local checkpoint's independent attention dimensions are preserved."""
    config = QwenConfig.from_pretrained(MODEL_PATH)
    assert config.hidden_size == 1024
    assert config.query_size == 2048
    assert config.kv_size == 1024
    assert config.num_hidden_layers == 28

