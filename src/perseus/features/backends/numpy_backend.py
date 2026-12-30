import numpy as np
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

