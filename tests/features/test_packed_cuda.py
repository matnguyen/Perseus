"""Regression tests for packed CUDA feature extraction."""

from dataclasses import replace

import numpy as np
import pytest

from perseus.features.batching import PackedEncoder
from perseus.features.taxonomy import TaxonomyLookup
from perseus.features.backends.numpy_backend import evaluate
from perseus.features.backends.packed import pack
from perseus.features.backends.cuda_backend import (
    CudaEvaluator,
    _inputs,
    _layout,
    _stage,
    _results,
)


# ============================================================
# Synthetic packed batches
# ============================================================

@pytest.fixture
def packed_batches():
    """
    Construct synthetic taxonomy tables and variable-sized
    packed sequence batches.

    Increasing and decreasing batch sizes exercise buffer
    allocation, growth and reuse.
    """

    rng = np.random.default_rng(1909)

    ids = np.arange(
        100,
        164,
        dtype=np.int64,
    )

    ancestors = rng.choice(
        np.r_[-1, ids[:8]],
        size=(64, 7),
    )

    # Include a taxid with entirely missing canonical ranks.

    ancestors[0] = -1

    lookup = TaxonomyLookup(
        canonical_ranks=tuple(range(7)),
        taxids=ids,
        ancestor_table=ancestors,
        rank_idx=rng.integers(
            -1,
            7,
            size=64,
            dtype=np.int8,
        ),
    )

    batches = []

    for n in (1, 2, 3, 7, 32, 2, 128, 1):

        records = []

        for s in range(n):

            sizes = (
                [1]
                if s == 0
                else rng.integers(
                    1,
                    9,
                    size=13,
                ).tolist()
            )

            obs = rng.integers(
                64,
                size=sum(sizes),
            )

            candidates = rng.integers(
                64,
                size=1 if s == 0 else 11,
            )

            # Ensure at least one candidate is observed.

            candidates[0] = obs[0]

            weights = rng.integers(
                1,
                200,
                size=len(obs),
            )

            records.append(
                (
                    s,
                    0,
                    sizes,
                    obs,
                    weights,
                    candidates,
                    ids[candidates],
                    ancestors[candidates[0]],
                )
            )

        batches.append(
            pack(records)
        )

    return lookup, batches


# ============================================================
# CUDA availability
# ============================================================

@pytest.fixture
def cuda_torch():
    """
    Fail if an explicitly requested GPU test cannot run.
    """

    import torch

    if not torch.cuda.is_available():
        pytest.fail("PERSEUS_TEST_CUDA=1 requires visible CUDA hardware and GPU PyTorch")

    return torch


# ============================================================
# Input validation
# ============================================================

@pytest.mark.parametrize(
    "field",
    ["observed", "candidates"],
)
@pytest.mark.parametrize(
    "invalid_index",
    [-1, 64],
)
def test_cuda_rejects_bad_index(
    packed_batches,
    field,
    invalid_index,
):
    """
    Reject negative and out-of-bounds taxonomy indices.
    """

    lookup, batches = packed_batches

    batch = batches[0]

    getattr(batch, field)[0] = invalid_index

    with pytest.raises(
        ValueError,
        match="Invalid packed taxonomy indices",
    ):

        _inputs(
            batch,
            len(lookup.taxids),
        )


@pytest.mark.parametrize(
    "field",
    [
        "seq_bins",
        "seq_candidates",
        "bin_ptr",
    ],
)
def test_cuda_rejects_bad_offsets(
    packed_batches,
    field,
):
    """
    Reject malformed packed offsets.
    """

    lookup, batches = packed_batches

    batch = batches[0]

    getattr(batch, field)[0] = 1

    with pytest.raises(
        ValueError,
        match="Invalid packed offsets",
    ):

        _inputs(
            batch,
            len(lookup.taxids),
        )


def test_cuda_rejects_bad_shapes(
    packed_batches,
):
    """
    Reject batches with inconsistent rank dimensions.
    """

    lookup, batches = packed_batches

    batch = batches[0]

    batch.truth = batch.truth[:, :6]

    with pytest.raises(
        ValueError,
        match="Inconsistent packed batch shapes",
    ):

        _inputs(
            batch,
            len(lookup.taxids),
        )


# ============================================================
# Consolidated input buffer layout
# ============================================================

def test_cuda_input_layout(
    packed_batches,
):
    """
    Verify alignment and exact reconstruction of all input
    arrays from the consolidated host buffer.
    """

    lookup, batches = packed_batches

    for batch in batches:

        inputs = _inputs(
            batch,
            len(lookup.taxids),
        )

        offsets, size = _layout(inputs)

        data = np.empty(
            size,
            dtype=np.uint8,
        )

        _stage(
            data,
            offsets,
            inputs,
        )

        previous_end = 0

        for a, start in zip(
            inputs,
            offsets,
            strict=True,
        ):

            # All input arrays must be eight-byte aligned.

            assert start % 8 == 0

            # Adjacent arrays must not overlap.

            assert start >= previous_end

            end = start + a.nbytes

            assert end <= size

            got = (
                data[start:end]
                .view(a.dtype)
                .reshape(a.shape)
            )

            np.testing.assert_array_equal(
                got,
                a,
            )

            previous_end = end

        assert previous_end == size


# ============================================================
# Consolidated output buffer reconstruction
# ============================================================

def test_cuda_output_layout(
    packed_batches,
):
    """
    Verify that packed feature and label outputs can be
    reconstructed without changing their values or dtypes.
    """

    lookup, batches = packed_batches

    for batch in batches:

        features, ptr, labels = evaluate(
            batch,
            lookup,
        )

        raw = np.concatenate(
            (
                features.ravel().view(np.uint8),
                labels.ravel(),
            )
        )

        x, offsets, y = _results(
            raw,
            ptr,
        )

        assert x.dtype == np.float32
        assert offsets.dtype == np.int64
        assert y.dtype == np.uint8

        np.testing.assert_array_equal(
            x,
            features,
        )

        np.testing.assert_array_equal(
            offsets,
            ptr,
        )

        np.testing.assert_array_equal(
            y,
            labels,
        )


# ============================================================
# Backend dispatch
# ============================================================

@pytest.mark.cuda
def test_cuda_backend_selection(
    monkeypatch,
    packed_batches,
    cuda_torch,
):
    """
    Verify that explicitly selecting CUDA initializes the
    CUDA evaluator without falling back to NumPy.
    """

    lookup, _ = packed_batches

    monkeypatch.setenv(
        "PERSEUS_PACKED_BACKEND",
        "cuda",
    )

    encoder = PackedEncoder(
        lookup,
        True,
        128,
    )

    assert isinstance(
        encoder.evaluate,
        CudaEvaluator,
    )

    assert encoder.evaluate.device.type == "cuda"

    assert all(
        table.is_cuda
        for table in encoder.evaluate.tables
    )


# ============================================================
# Exact CUDA feature equivalence
# ============================================================

@pytest.mark.cuda
def test_cuda_exact(
    monkeypatch,
    packed_batches,
    cuda_torch,
):
    """
    Compare CUDA feature extraction against the packed NumPy
    reference implementation using exact equality.
    """

    torch = cuda_torch

    lookup, batches = packed_batches

    monkeypatch.setenv(
        "PERSEUS_PACKED_BACKEND",
        "cuda",
    )

    with torch.cuda.stream(
        torch.cuda.Stream()
    ):

        encoder = PackedEncoder(
            lookup,
            True,
            128,
        )

        fn = encoder.evaluate

        assert isinstance(
            fn,
            CudaEvaluator,
        )

        for batch in batches:

            actual = fn(
                batch,
                lookup,
            )

            expected = evaluate(
                batch,
                lookup,
            )

            for got, reference in zip(
                actual,
                expected,
                strict=True,
            ):

                assert got.dtype == reference.dtype
                assert got.shape == reference.shape

                np.testing.assert_array_equal(
                    got,
                    reference,
                )


# ============================================================
# Buffer allocation and reuse
# ============================================================

@pytest.mark.cuda
def test_cuda_buffer_reuse(
    monkeypatch,
    packed_batches,
    cuda_torch,
):
    """
    Verify pinned memory allocation, device buffer reuse
    and preservation of previously returned outputs.
    """

    torch = cuda_torch

    lookup, batches = packed_batches

    monkeypatch.setenv(
        "PERSEUS_PACKED_BACKEND",
        "cuda",
    )

    with torch.cuda.stream(
        torch.cuda.Stream()
    ):

        encoder = PackedEncoder(
            lookup,
            True,
            128,
        )

        fn = encoder.evaluate

        assert isinstance(
            fn,
            CudaEvaluator,
        )

        # Evaluate batches with increasing and decreasing
        # memory requirements.

        results = [
            fn(batch, lookup)
            for batch in batches
        ]

        assert fn._host_in.is_pinned()
        assert fn._dev_in.is_cuda
        assert fn._dev_out.is_cuda

        # Record allocated buffer addresses.

        buffers = (
            fn._host_in.data_ptr(),
            fn._dev_in.data_ptr(),
            fn._dev_out.data_ptr(),
        )

        capacities = (
            fn._in_capacity,
            fn._out_capacity,
        )

        # A smaller batch should reuse existing buffers.

        fn(
            batches[0],
            lookup,
        )

        assert buffers == (
            fn._host_in.data_ptr(),
            fn._dev_in.data_ptr(),
            fn._dev_out.data_ptr(),
        )

        assert capacities == (
            fn._in_capacity,
            fn._out_capacity,
        )

        # Earlier outputs must remain valid after subsequent
        # buffer growth and reuse.

        for batch, actual in zip(
            batches,
            results,
            strict=True,
        ):

            expected = evaluate(
                batch,
                lookup,
            )

            for got, reference in zip(
                actual,
                expected,
                strict=True,
            ):

                assert got.dtype == reference.dtype
                assert got.shape == reference.shape

                np.testing.assert_array_equal(
                    got,
                    reference,
                )


# ============================================================
# Taxonomy consistency
# ============================================================

@pytest.mark.cuda
def test_cuda_rejects_changed_taxonomy(
    packed_batches,
    cuda_torch,
):
    """
    Prevent accidental reuse of GPU taxonomy tables with
    a different taxonomy lookup.
    """

    lookup, batches = packed_batches

    evaluator = CudaEvaluator(
        lookup
    )

    other_lookup = replace(lookup)

    with pytest.raises(
        ValueError,
        match="Taxonomy changed",
    ):

        evaluator(
            batches[0],
            other_lookup,
        )
