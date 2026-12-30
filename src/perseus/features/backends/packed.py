"""
Packed cross-sequence feature extraction.

Supports NumPy and native C++ CPU backends.
"""


from dataclasses import dataclass
from itertools import accumulate, chain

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

