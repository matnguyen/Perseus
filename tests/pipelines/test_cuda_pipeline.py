"""GPU tests. Hardware-independent CUDA error tests live in test_extraction_backends."""
import os
import sys

import pytest

from .helpers import DATA, assert_filtered, assert_shard_matches, extract, run_cmd, single_shard

pytestmark = [pytest.mark.pipeline, pytest.mark.cuda]


def test_extract_cuda_matches_reference(tmp_path, taxonomy_db):
    shard, _ = extract(tmp_path / "cuda", taxonomy_db, "cuda")
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))


def test_extract_cuda_matches_cpu(tmp_path, taxonomy_db):
    cpu, _ = extract(tmp_path / "cpu", taxonomy_db, "cpu")
    cuda, _ = extract(tmp_path / "cuda", taxonomy_db, "cuda")
    assert_shard_matches(cuda, cpu)


def test_extract_cuda_backend_execution(tmp_path, taxonomy_db):
    # Successful compiled calls must match the number of packed batches.
    shard, _ = extract(tmp_path / "cuda", taxonomy_db, "cuda", probe=True)
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))


@pytest.mark.parametrize("batch,pairs", [
    (128, 131072), (256, 262144), (512, 524288), (1024, 1048576),
])
def test_extract_cuda_batch_invariance(tmp_path, taxonomy_db, batch, pairs):
    shard, _ = extract(tmp_path / "cuda", taxonomy_db, "cuda", batch=batch, pairs=pairs)
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))


def test_extract_cuda_split_sequences(tmp_path, taxonomy_db):
    # 128 fits the largest observation list but forces candidate splitting.
    shard, reports = extract(tmp_path / "cuda", taxonomy_db, "cuda",
                             batch=128, pairs=128, probe=True)
    assert sum(r.get("split_sequences", 0) for r in reports) > 0, reports
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))


def test_extract_cuda_then_filter(tmp_path, taxonomy_db, monkeypatch):
    output = tmp_path / "cuda"
    shard, _ = extract(output, taxonomy_db, "cuda")
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))
    # Match the device used to generate the filter reference.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    result = tmp_path / "filtered.tsv"
    run_cmd([sys.executable, "-m", "perseus.cli", "filter", str(output),
             str(DATA / "test_kraken.txt"), str(result), str(taxonomy_db)])
    assert_filtered(result)


@pytest.mark.nsys
def test_cuda_kernel_visible_in_nsight(tmp_path, taxonomy_db):
    nsys = os.environ.get("NSYS", "nsys")
    report = tmp_path / "extract"
    shard, _ = extract(tmp_path / "cuda", taxonomy_db, "cuda", prefix=[
        nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
        "-o", str(report),
    ])
    assert_shard_matches(shard, single_shard(DATA / "test_shards"))
    stats = run_cmd([nsys, "stats", "--report", "cuda_gpu_kern_sum",
                     "--format", "csv", str(report) + ".nsys-rep"])
    assert "perseus_packed_rows" in stats.stdout, stats.stdout + stats.stderr
