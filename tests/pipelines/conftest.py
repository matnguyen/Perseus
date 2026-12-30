import pytest
import torch


@pytest.fixture(autouse=True)
def cpu_only_pipeline(monkeypatch):
    """Use CPU for in-process filtering and for child CLI processes."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

@pytest.fixture(scope="session")
def frozen_taxonomy(tmp_path_factory):
    """Build once per pytest worker from committed, checksum-verified files."""
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    output = tmp_path_factory.mktemp("taxonomy")
    subprocess.run(
        [sys.executable, str(root / "tools" / "freeze_taxonomy.py"), "--build", str(output)],
        check=True,
    )
    return output


@pytest.fixture
def taxonomy_db(frozen_taxonomy, tmp_path):
    """Isolate each CLI invocation from writes by other pipeline tests."""
    import shutil

    return shutil.copytree(frozen_taxonomy, tmp_path / "db")
