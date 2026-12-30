from pathlib import Path

import pytest

from perseus.features.config import resolve_config


def test_backend_resolution():
    assert resolve_config(env={}).backend == "cpu"
    assert resolve_config(env={"PERSEUS_PACKED_BATCH": "5"}).backend == "numpy"
    cuda = resolve_config("cuda", env={"PERSEUS_PACKED_BACKEND": "native"})
    assert (cuda.backend, cuda.batch_size, cuda.pair_limit, cuda.policy) == (
        "cuda",
        1024,
        1048576,
        "expanded",
    )
    assert cuda.workers(0, lambda: 8) == 1
    with pytest.raises(ValueError):
        cuda.workers(2, lambda: 8)
    assert resolve_config("native", batch_size=0, env={}).backend == "cpu"


@pytest.mark.parametrize(
    "kwargs",
    [dict(backend="cuda_v10"), dict(pair_limit=0), dict(batch_size=-1), dict(policy="other")],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        resolve_config(**kwargs, env={})


def test_cleanup_after_failure(monkeypatch, tmp_path):
    from perseus.commands import extract

    sentinel = tmp_path / "ete3_other_job"
    sentinel.mkdir()
    roots = []

    def fail(*args):
        root = Path(args[-1])
        roots.append(root)
        (root / "scratch").touch()
        raise RuntimeError("injected")

    monkeypatch.setattr(extract, "_extract", fail)
    with pytest.raises(RuntimeError, match="injected"):
        extract.read_kraken_file("unused", tmp_path, tmp_path, threads=1)
    assert roots and not roots[0].exists()
    assert sentinel.is_dir()


def test_wrong_channels(monkeypatch, tmp_path):
    from perseus.utils import io_utils as io

    monkeypatch.setattr(io.globals, "_shared_out_dir", str(tmp_path), raising=False)
    monkeypatch.setattr(io, "_next_worker_part_name", lambda _: "part.pt")
    with pytest.raises(ValueError, match="Invalid feature shape"):
        io._write_rows_streaming_shards([dict(bins=[[1]], seq_id="broken")])
    assert not list(tmp_path.iterdir())
