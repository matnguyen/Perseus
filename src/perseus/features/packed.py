"""
Packed cross-sequence feature extraction.

Supports NumPy and native C++ CPU backends.
"""

import ctypes
import os

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, chain
from pathlib import Path

import numpy as np


# ============================================================
# Packed batch representation
# ============================================================

@dataclass(slots=True)
class PackedBatch:

    # Sequence -> spatial bin offsets
    seq_bins: np.ndarray

    # Sequence -> candidate offsets
    seq_candidates: np.ndarray

    # Spatial bin -> nonzero observation offsets
    bin_ptr: np.ndarray

    # Observed taxid indices into the taxonomy lookup
    observed: np.ndarray

    # K-mer counts corresponding to observed taxids
    counts: np.ndarray

    # Candidate indices into the taxonomy lookup
    candidates: np.ndarray

    # Candidate leaf taxids
    leaves: np.ndarray

    # Reference lineage for each sequence
    truth: np.ndarray


# ============================================================
# Offset construction
# ============================================================

def _ptr(lengths):
    """
    Construct an exclusive prefix sum with a terminal offset.
    """

    return np.fromiter(
        accumulate(
            lengths,
            initial=0,
        ),
        dtype=np.int64,
    )


# ============================================================
# Pack multiple sequences into contiguous numerical arrays
# ============================================================

def pack(records):
    """
    Convert collected sequence records into a packed batch.

    Each record contains:
        0: sequence ID
        1: true taxid
        2: nonzero counts per spatial bin
        3: observed taxonomy indices
        4: observed k-mer counts
        5: candidate taxonomy indices
        6: candidate leaf taxids
        7: reference canonical ancestors
    """

    return PackedBatch(

        seq_bins=_ptr(
            len(r[2])
            for r in records
        ),

        seq_candidates=_ptr(
            len(r[5])
            for r in records
        ),

        bin_ptr=_ptr(
            n
            for r in records
            for n in r[2]
        ),

        observed=np.fromiter(
            chain.from_iterable(
                r[3] for r in records
            ),
            dtype=np.int64,
        ),

        counts=np.fromiter(
            chain.from_iterable(
                r[4] for r in records
            ),
            dtype=np.float32,
        ),

        candidates=np.fromiter(
            chain.from_iterable(
                r[5] for r in records
            ),
            dtype=np.int64,
        ),

        leaves=np.fromiter(
            chain.from_iterable(
                r[6] for r in records
            ),
            dtype=np.int64,
        ),

        truth=np.asarray(
            [
                r[7]
                for r in records
            ],
            dtype=np.int64,
        ),
    )


# ============================================================
# Expand variable-length ranges for NumPy computation
# ============================================================

def _expand(starts, sizes):
    """
    Concatenate variable-length index ranges.

    Returns expanded indices and their corresponding offsets.
    """

    ptr = np.empty(
        len(sizes) + 1,
        dtype=np.int64,
    )

    ptr[0] = 0

    np.cumsum(
        sizes,
        out=ptr[1:],
    )

    indices = (
        np.arange(ptr[-1])
        +
        np.repeat(
            starts - ptr[:-1],
            sizes,
        )
    )

    return indices, ptr


# ============================================================
# NumPy packed feature extraction
# ============================================================

def evaluate(batch, lookup):
    """
    Evaluate all candidate-bin combinations in a packed batch.

    Output ordering:
        sequence -> candidate -> spatial bin
    """

    # --------------------------------------------------------
    # Associate each candidate with its sequence.
    # --------------------------------------------------------

    seq = np.repeat(
        np.arange(len(batch.truth)),
        np.diff(batch.seq_candidates),
    )

    # --------------------------------------------------------
    # Expand sequence bin ranges across candidates.
    # --------------------------------------------------------

    bins, out_ptr = _expand(
        batch.seq_bins[seq],
        np.diff(batch.seq_bins)[seq],
    )

    # --------------------------------------------------------
    # Expand nonzero observations across candidate-bin pairs.
    # --------------------------------------------------------

    entries, segments = _expand(
        batch.bin_ptr[bins],
        np.diff(batch.bin_ptr)[bins],
    )

    obs = batch.observed[entries]

    weights = batch.counts[entries]

    # --------------------------------------------------------
    # Retrieve canonical candidate ancestors.
    # --------------------------------------------------------

    predicted = lookup.ancestor_table[
        batch.candidates
    ]

    # --------------------------------------------------------
    # Compute rank labels.
    # --------------------------------------------------------

    labels = (
        (predicted != -1)
        &
        (predicted == batch.truth[seq])
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Associate each observation with its candidate.
    # --------------------------------------------------------

    owner = np.repeat(
        np.arange(len(seq)),
        np.diff(out_ptr),
    )

    pairs = np.repeat(
        owner,
        np.diff(segments),
    )

    target = predicted[pairs]

    ids = lookup.taxids[obs]

    # --------------------------------------------------------
    # Compute lineage support.
    # --------------------------------------------------------

    support = (
        (target != -1)
        &
        (lookup.ancestor_table[obs] == target)
    )

    # --------------------------------------------------------
    # Compute in-lineage evidence.
    # --------------------------------------------------------

    membership = support & (
        (ids[:, None] == target)
        |
        (
            lookup.rank_idx[obs, None]
            ==
            np.arange(target.shape[1])
        )
    )

    # --------------------------------------------------------
    # Segmented reductions over candidate-bin observations.
    # --------------------------------------------------------

    starts = segments[:-1]

    totals = np.add.reduceat(
        weights,
        starts,
    )

    inside = np.add.reduceat(
        membership * weights[:, None],
        starts,
        axis=0,
    )

    supported = np.add.reduceat(
        support * weights[:, None],
        starts,
        axis=0,
    )

    # --------------------------------------------------------
    # Construct the feature matrix.
    # --------------------------------------------------------

    output = np.empty(
        (
            len(bins),
            1 + 3 * target.shape[1],
        ),
        dtype=np.float32,
    )

    # Leaf evidence.

    output[:, 0] = np.add.reduceat(
        weights * (
            ids == batch.leaves[pairs]
        ),
        starts,
    )

    # In-lineage evidence.

    output[:, 1::3] = inside

    # Out-of-lineage evidence.

    output[:, 2::3] = (
        totals[:, None] - supported
    )

    # Descendant evidence.

    output[:, 3::3] = (
        supported - inside
    )

    # Normalize all feature channels.

    output /= totals[:, None]

    return output, out_ptr, labels


# ============================================================
# Native CPU kernel loading
# ============================================================

@lru_cache(maxsize=1)
def _kernel():
    """
    Load the compiled C++ feature extraction kernel once
    per worker process.
    """

    lib = ctypes.CDLL(
        str(
            Path(__file__).with_name(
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

class PackedEncoder:
    """
    Accumulate sequence-level evidence and evaluate multiple
    sequences in a single packed computation.

    Bound batches using both sequence count and the total
    number of candidate-observation pairs.
    """

    def __init__(
        self,
        lookup,
        numpy_bins,
        batch_size,
        pair_limit=131072,
    ):

        if batch_size <= 0 or pair_limit <= 0:

            raise ValueError(
                "Batch size and pair limit must be positive"
            )

        self.lookup = lookup

        self.numpy_bins = numpy_bins

        self.batch_size = batch_size

        self.pair_limit = pair_limit

        mode = os.environ.get(
            "PERSEUS_PACKED_BACKEND",
            "numpy",
        ).strip().lower()

        if mode == "cuda":

            from .packed_cuda import CudaEvaluator

            self.evaluate = CudaEvaluator(
                lookup
            )

        elif mode == "native":

            self.evaluate = evaluate_native

        elif mode == "numpy":

            self.evaluate = evaluate

        else:

            raise ValueError(
                f"Unknown PERSEUS_PACKED_BACKEND={mode!r}. "
                "Expected numpy, native, or cuda."
            )

        self.pending = []
        self.pairs = 0

    # ========================================================
    # Configuration
    # ========================================================

    @classmethod
    def configured(
        cls,
        lookup,
        numpy_bins,
    ):

        size = int(
            os.environ.get(
                "PERSEUS_PACKED_BATCH",
                "0",
            )
        )

        if size == 0 or lookup is None:
            return None

        return cls(
            lookup,
            numpy_bins,
            size,
            int(
                os.environ.get(
                    "PERSEUS_PACKED_PAIRS",
                    "131072",
                )
            ),
        )

    # ========================================================
    # Submit one sequence
    # ========================================================

    def submit(
        self,
        seq_id,
        true_tax,
        bins,
        tids,
        inputs,
        truth,
    ):
        """
        Submit a sequence to the packed encoder.

        Yield previously buffered results when necessary.

        Generator return value:
            True: sequence accepted into packed computation
            False: use the existing V7 implementation
        """

        sizes = [
            len(d)
            for d in bins
        ]

        work = sum(sizes) * len(tids)

        # ----------------------------------------------------
        # Flush when either batch limit is reached.
        # ----------------------------------------------------

        if self.pending and (
            len(self.pending) >= self.batch_size
            or self.pairs + work > self.pair_limit
        ):

            yield from self.flush()

        # ----------------------------------------------------
        # Preserve V7 behavior for unsupported inputs.
        #
        # Standard Kraken2 bins contain positive integer
        # counts whose sums are exactly representable in
        # float32.
        # ----------------------------------------------------

        if (
            not work
            or work > self.pair_limit
            or not all(sizes)
            or any(
                sum(d.values()) > 2**24
                for d in bins
            )
            or any(
                type(v) is not int or v <= 0
                for d in bins
                for v in d.values()
            )
        ):

            yield from self.flush()

            return False

        # ----------------------------------------------------
        # Convert taxids into numerical taxonomy indices.
        # ----------------------------------------------------

        index = self.lookup.row_by_taxid

        try:

            obs = [
                index[t]
                for d in bins
                for t in d
            ]

            candidates = [
                index[t]
                for t in tids
            ]

        except KeyError:

            # Preserve original fallback taxonomy behavior.

            yield from self.flush()

            return False

        # ----------------------------------------------------
        # Collect nonzero observations.
        # ----------------------------------------------------

        counts = [
            v
            for d in bins
            for v in d.values()
        ]

        # ----------------------------------------------------
        # Retrieve candidate leaf taxids.
        # ----------------------------------------------------

        leaves = [
            int(lineage[-1])
            for lineage, _ in inputs
        ]

        # ----------------------------------------------------
        # Store pending sequence metadata.
        # ----------------------------------------------------

        self.pending.append(
            (
                seq_id,
                true_tax,
                sizes,
                obs,
                counts,
                candidates,
                leaves,
                [
                    -1 if t is None else t
                    for t in truth
                ],
            )
        )

        self.pairs += work

        return True

    # ========================================================
    # Execute a packed batch
    # ========================================================

    def flush(self):

        if not self.pending:
            return

        records = self.pending

        self.pending = []

        self.pairs = 0

        batch = pack(records)

        out, ptr, labels = self.evaluate(
            batch,
            self.lookup,
        )

        k = 0

        # ----------------------------------------------------
        # Restore original sequence and candidate ordering.
        # ----------------------------------------------------

        for record in records:

            for idx in record[5]:

                matrix = out[
                    ptr[k]:ptr[k + 1]
                ]

                yield {
                    "seq_id": record[0],

                    "true_taxon": record[1],

                    "taxon": int(
                        self.lookup.taxids[idx]
                    ),

                    "labels_per_rank": (
                        labels[k].tolist()
                    ),

                    "bins": (
                        matrix.copy()
                        if self.numpy_bins
                        else matrix.tolist()
                    ),
                }

                k += 1