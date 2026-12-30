from dataclasses import dataclass
from typing import Iterable
import numpy as np
def _to_unique_taxids(
    taxids: Iterable[int],
) -> np.ndarray:

    if isinstance(taxids, np.ndarray):

        arr = np.asarray(
            taxids,
            dtype=np.int64,
        ).ravel()

    else:

        arr = np.fromiter(
            (int(t) for t in taxids),
            dtype=np.int64,
        )

    if arr.size == 0:
        return np.empty(
            0,
            dtype=np.int64,
        )

    return np.unique(arr)


@dataclass(slots=True)
class EncodedSequenceBins:
    taxids: np.ndarray

    # shape:
    #   bins × taxids
    counts: np.ndarray

    # shape:
    #   bins
    totals: np.ndarray


def encode_sequence_bins(
    bins,
    sequence_taxids=None,
):
    """
    Encode spatial bin dictionaries into a dense count matrix.

    Taxid-to-column mapping is constructed once per sequence
    and reused across all spatial bins.

    Parameters
    ----------
    bins : sequence of dict
        Per-bin taxid-to-count mappings.

    sequence_taxids : iterable or None
        Optional predefined taxid ordering. Taxids are
        deduplicated and sorted before encoding.

    Returns
    -------
    EncodedSequenceBins
        Sorted taxids, dense float32 counts and bin totals.
    """

    # ========================================================
    # Determine the sorted unique taxids for this sequence.
    # ========================================================

    if sequence_taxids is None:

        taxid_set = set()

        for bin_counts in bins:

            taxid_set.update(
                int(t)
                for t in bin_counts.keys()
            )

        taxids = np.fromiter(
            taxid_set,
            dtype=np.int64,
            count=len(taxid_set),
        )

        taxids.sort()

    else:

        taxids = _to_unique_taxids(
            sequence_taxids
        )

    n_bins = len(bins)
    n_taxa = len(taxids)

    # ========================================================
    # Allocate output arrays.
    # ========================================================

    X = np.zeros(
        (n_bins, n_taxa),
        dtype=np.float32,
    )

    totals = np.zeros(
        n_bins,
        dtype=np.float32,
    )

    if n_taxa == 0:

        return EncodedSequenceBins(
            taxids=taxids,
            counts=X,
            totals=totals,
        )

    # ========================================================
    # Construct taxid-to-column mapping once per sequence.
    #
    # Use Python integer keys for direct dictionary lookup.
    # ========================================================

    columns = {
        tid: i
        for i, tid in enumerate(
            taxids.tolist()
        )
    }

    # ========================================================
    # Populate the count matrix directly.
    #
    # Avoid constructing intermediate NumPy arrays and
    # performing searchsorted for each spatial bin.
    # ========================================================

    for b, bin_counts in enumerate(bins):

        if not bin_counts:
            continue

        total = 0
        exact = True

        try:

            for tid, count in bin_counts.items():

                X[b, columns[int(tid)]] = count

                if (
                    type(count) is int
                    and count >= 0
                ):

                    total += count

                else:

                    exact = False

        except KeyError as exc:

            raise ValueError(
                "Bin contains taxid absent "
                "from sequence_taxids"
            ) from exc

        # ====================================================
        # Nonnegative integer counts with totals <= 2**24
        # are exactly representable in float32.
        #
        # Preserve the original NumPy reduction behavior
        # for other input types and unusually large totals.
        # ====================================================

        if exact and total <= 2**24:

            totals[b] = total

        else:

            vals = np.fromiter(
                bin_counts.values(),
                dtype=np.float32,
                count=len(bin_counts),
            )

            totals[b] = vals.sum(
                dtype=np.float32
            )

    return EncodedSequenceBins(
        taxids=taxids,
        counts=X,
        totals=totals,
    )


# ============================================================
# All-bin matrix implementation
# ============================================================

