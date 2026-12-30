import numpy as np
import pytest
from types import SimpleNamespace

from perseus.features.packed import PackedEncoder, evaluate, pack
from perseus.features.packed_cuda import _inputs
from perseus.features.packed_cuda_v10 import (
    CudaEvaluatorV10, _layout, _stage, _results,
)


def fixture_batches():
    ids = np.arange(100, 164, dtype=np.int64)
    rng = np.random.default_rng(10)
    ancestors = rng.choice(np.r_[-1, ids[:8]], size=(64, 7))
    ancestors[0] = -1
    lookup = SimpleNamespace(
        canonical_ranks=tuple(range(7)), taxids=ids, ancestor_table=ancestors,
        rank_idx=rng.integers(-1, 7, size=64, dtype=np.int8),
    )
    batches = []
    for n in (1, 3, 32, 2, 128, 1):
        records = []
        for s in range(n):
            sizes = [1] if s == 0 else rng.integers(1, 9, size=13).tolist()
            obs = rng.integers(64, size=sum(sizes))
            cand = rng.integers(64, size=1 if s == 0 else 11)
            cand[0] = obs[0]
            weights = rng.integers(1, 200, size=len(obs))
            records.append((s, 0, sizes, obs, weights, cand,
                            ids[cand], ancestors[cand[0]]))
        batches.append(pack(records))
    return lookup, batches


def test_layout_and_results():
    lookup, batches = fixture_batches()
    for batch in batches:
        inputs = _inputs(batch, len(lookup.taxids))
        offsets, size = _layout(inputs)
        data = np.empty(size, dtype=np.uint8)
        _stage(data, offsets, inputs)
        for a, start in zip(inputs, offsets, strict=True):
            assert start % 8 == 0
            got = data[start:start+a.nbytes].view(a.dtype).reshape(a.shape)
            np.testing.assert_array_equal(got, a)
        features, ptr, labels = evaluate(batch, lookup)
        raw = np.concatenate((features.ravel().view(np.uint8), labels.ravel()))
        x, _, y = _results(raw, ptr)
        np.testing.assert_array_equal(x, features)
        np.testing.assert_array_equal(y, labels)


def test_v10_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires a GPU")
    lookup, batches = fixture_batches()
    monkeypatch.setenv("PERSEUS_PACKED_BACKEND", "cuda_v10")
    with torch.cuda.stream(torch.cuda.Stream()):
        fn = PackedEncoder(lookup, True, 128).evaluate
        assert isinstance(fn, CudaEvaluatorV10)
        results = [fn(batch, lookup) for batch in batches]
        assert fn._host_in.is_pinned()
        buffers = (fn._dev_in.data_ptr(), fn._dev_out.data_ptr())
        fn(batches[0], lookup)
        assert buffers == (fn._dev_in.data_ptr(), fn._dev_out.data_ptr())
        # Older outputs must survive both growth and reuse.
        for batch, actual in zip(batches, results, strict=True):
            for got, expected in zip(actual, evaluate(batch, lookup), strict=True):
                assert got.dtype == expected.dtype
                np.testing.assert_array_equal(got, expected)