import ctypes
import numpy as np
from functools import lru_cache
from pathlib import Path
@lru_cache(maxsize=1)
def _kernel():
    """
    Load the compiled C++ feature extraction kernel once
    per worker process.
    """

    lib = ctypes.CDLL(
        str(
            Path(__file__).parent.parent.joinpath(
                "_packed_cpu.so"
            )
        )
    )

    fn = lib.perseus_packed_cpu

    fn.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
    ] + [
        ctypes.c_void_p
    ] * 14

    fn.restype = None

    return fn


# ============================================================
# Native CPU feature extraction
# ============================================================

def evaluate_native(batch, lookup):
    """
    Evaluate packed features using the native C++ kernel.

    Validate dimensions, offsets, indices and memory layout
    before passing pointers into native code.
    """

    b = batch

    n = len(b.seq_bins) - 1
    r = len(lookup.canonical_ranks)

    m = len(b.candidates)
    t = len(lookup.taxids)

    # --------------------------------------------------------
    # Validate dimensions.
    # --------------------------------------------------------

    if (
        not n
        or r < 1
        or b.truth.shape != (n, r)
        or b.leaves.shape != (m,)
        or b.counts.shape != b.observed.shape
        or len(b.seq_candidates) != n + 1
        or lookup.ancestor_table.shape != (t, r)
        or lookup.rank_idx.shape != (t,)
    ):

        raise ValueError(
            "Inconsistent batch dimensions"
        )

    # --------------------------------------------------------
    # Validate packed offsets.
    # --------------------------------------------------------

    for a, count in (
        (b.seq_bins, len(b.bin_ptr) - 1),
        (b.seq_candidates, m),
        (b.bin_ptr, len(b.observed)),
    ):

        if (
            a[0] != 0
            or a[-1] != count
            or np.any(a[1:] <= a[:-1])
        ):

            raise ValueError(
                "Invalid offsets"
            )

    # --------------------------------------------------------
    # Validate taxonomy lookup indices.
    # --------------------------------------------------------

    for a in (
        b.observed,
        b.candidates,
    ):

        if a.min() < 0 or a.max() >= t:

            raise ValueError(
                "Invalid taxonomy index"
            )

    # --------------------------------------------------------
    # Allocate output arrays.
    # --------------------------------------------------------

    rows = int(
        np.dot(
            np.diff(b.seq_bins),
            np.diff(b.seq_candidates),
        )
    )

    out = np.zeros(
        (
            rows,
            1 + 3 * r,
        ),
        dtype=np.float32,
    )

    ptr = np.empty(
        m + 1,
        dtype=np.int64,
    )

    labels = np.empty(
        (m, r),
        dtype=np.uint8,
    )

    # --------------------------------------------------------
    # Kernel arguments.
    # --------------------------------------------------------

    arrays = (
        b.seq_bins,
        b.seq_candidates,
        b.bin_ptr,
        b.observed,
        b.counts,
        b.candidates,
        b.leaves,
        b.truth,
        lookup.taxids,
        lookup.ancestor_table,
        lookup.rank_idx,
        out,
        ptr,
        labels,
    )

    specs = [
        (np.int64, 1),
        (np.int64, 1),
        (np.int64, 1),
        (np.int64, 1),
        (np.float32, 1),
        (np.int64, 1),
        (np.int64, 1),
        (np.int64, 2),
        (np.int64, 1),
        (np.int64, 2),
        (np.int8, 1),
        (np.float32, 2),
        (np.int64, 1),
        (np.uint8, 2),
    ]

    # --------------------------------------------------------
    # Validate memory layout.
    # --------------------------------------------------------

    for a, (dtype, ndim) in zip(
        arrays,
        specs,
        strict=True,
    ):

        if (
            a.dtype != dtype
            or a.ndim != ndim
            or not a.flags.c_contiguous
            or not a.flags.aligned
        ):

            raise ValueError(
                "Unexpected buffer layout"
            )

    # --------------------------------------------------------
    # Execute native kernel.
    # --------------------------------------------------------

    _kernel()(
        n,
        r,
        *(
            a.ctypes.data
            for a in arrays
        ),
    )

    return out, ptr, labels


# ============================================================
# Cross-sequence batch manager
# ============================================================

