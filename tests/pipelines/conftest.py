import pytest
import torch


@pytest.fixture(autouse=True)
def cpu_only_pipeline(monkeypatch):
    """Use CPU for in-process filtering and for child CLI processes."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)