import pytest


@pytest.fixture(autouse=True)
def reset_packed_environment(monkeypatch):
    """Isolate feature tests from external backend configuration."""

    for variable in (
        "PERSEUS_PACKED_BACKEND",
        "PERSEUS_PACKED_BATCH",
        "PERSEUS_PACKED_PAIRS",
    ):
        monkeypatch.delenv(variable, raising=False)