"""Portable pipeline checks and optional native extension validation."""
import subprocess

import pytest

from .helpers import DATA, assert_shard_matches, command, extract, single_shard

pytestmark = pytest.mark.pipeline


@pytest.mark.parametrize("backend", [
    "cpu", "numpy", pytest.param("native", marks=pytest.mark.native),
])
def test_extract_matches_reference(tmp_path, taxonomy_db, backend):
    actual, _ = extract(tmp_path / backend, taxonomy_db, backend, probe=backend == "native")
    assert_shard_matches(actual, single_shard(DATA / "test_shards"))


@pytest.mark.parametrize("workers,message", [
    pytest.param(1, "CUDA requested but unavailable", id="unavailable"),
    pytest.param(4, "CUDA extraction supports --threads 1", id="multithread-rejected"),
])
def test_cuda_errors_without_gpu(tmp_path, taxonomy_db, workers, message):
    # Intentionally unmarked so ordinary hosted CI exercises both error paths.
    output = tmp_path / "rejected"
    result = subprocess.run(command(output, taxonomy_db, "cuda", workers),
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert message in result.stderr, result.stderr
    assert not (output / "manifest.json").exists()
    assert not list(output.glob("*.pt"))


def test_expanded_split_on_cpu(tmp_path, taxonomy_db):
    """Exercise the same split policy on ordinary CI without a CUDA driver."""
    actual, reports = extract(tmp_path / "split", taxonomy_db, "numpy",
                              batch=128, pairs=128, policy="expanded")
    assert sum(r.get("split_sequences", 0) for r in reports) > 0, reports
    assert all(not r.get("fallback_candidates", 0) for r in reports)
    assert_shard_matches(actual, single_shard(DATA / "test_shards"))
