"""Run from the repository root with PYTHONPATH=src."""
from types import SimpleNamespace

import numpy as np
import pytest

from perseus.features.packed import PackedEncoder, evaluate, pack
from perseus.features.packed_cuda import _inputs


def cases():
    rng = np.random.default_rng(1909)
    ids = np.arange(100, 164, dtype=np.int64)
    ancestors = rng.choice(np.r_[-1, ids[:8]], size=(64, 7))
    ancestors[0] = -1
    lookup = SimpleNamespace(
        canonical_ranks=tuple(range(7)), taxids=ids, ancestor_table=ancestors,
        rank_idx=rng.integers(-1, 7, size=64, dtype=np.int8),
    )
    for count in (1, 2, 7, 32, 128):
        records = []
        for s in range(count):
            sizes = rng.integers(1, 9, size=1 if s == 0 else 13).tolist()
            obs = rng.integers(64, size=sum(sizes))
            candidates = rng.integers(64, size=1 if s == 0 else 11)
            candidates[0] = obs[0]
            weights = rng.integers(1, 200, size=len(obs))
            records.append((s, 0, sizes, obs, weights, candidates,
                            ids[candidates], ancestors[candidates[0]]))
        yield pack(records), lookup


def test_cuda_rejects_bad_index():
    batch, lookup = next(cases())
    batch.observed[0] = len(lookup.taxids)
    with pytest.raises(ValueError):
        _inputs(batch, len(lookup.taxids))


def test_cuda_exact(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    monkeypatch.setenv("PERSEUS_PACKED_BACKEND", "cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch, lookup in cases():
            enc = PackedEncoder(lookup, True, 128)
            actual = enc.evaluate(batch, lookup)
            for result, expected in zip(actual, evaluate(batch, lookup), strict=True):
                assert result.dtype == expected.dtype
                np.testing.assert_array_equal(result, expected)
