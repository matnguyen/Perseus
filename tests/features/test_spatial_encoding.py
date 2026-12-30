import numpy as np

from perseus.features.features import (
    encode_sequence_bins,
)


def test_spatial_encoding():

    bins = [
        {30: 2, 10: 3},
        {},
        {"10": 4, 20: 1},
        {30: 0.25, 10: 0.5},
        {30: 2**24, 10: 1, 20: 1},
    ]

    result = encode_sequence_bins(
        bins,
        sequence_taxids=[
            30,
            10,
            20,
            10,
            40,
        ],
    )

    # ========================================================
    # Verify sorted, unique taxid ordering.
    # ========================================================

    np.testing.assert_array_equal(
        result.taxids,
        [10, 20, 30, 40],
    )

    # ========================================================
    # Verify count matrix construction.
    # ========================================================

    np.testing.assert_array_equal(
        result.counts,
        [
            [3, 0, 2, 0],
            [0, 0, 0, 0],
            [4, 1, 0, 0],
            [0.5, 0, 0.25, 0],
            [1, 1, 2**24, 0],
        ],
    )

    # ========================================================
    # Verify exact agreement with V4 float32 reductions.
    # ========================================================

    expected = [
        np.fromiter(
            d.values(),
            dtype=np.float32,
        ).sum(
            dtype=np.float32
        )
        for d in bins
    ]

    np.testing.assert_array_equal(
        result.totals,
        expected,
    )

    # ========================================================
    # Verify output dtypes.
    # ========================================================

    assert result.taxids.dtype == np.int64
    assert result.counts.dtype == np.float32
    assert result.totals.dtype == np.float32

    # ========================================================
    # Verify empty bins.
    # ========================================================

    assert encode_sequence_bins(
        [{}, {}]
    ).counts.shape == (2, 0)

    # ========================================================
    # Verify missing taxid validation.
    # ========================================================

    with np.testing.assert_raises_regex(
        ValueError,
        "absent from sequence_taxids",
    ):

        encode_sequence_bins(
            [{20: 1}],
            sequence_taxids=[10, 30],
        )

def test_randomized_spatial_encoding():

    rng = np.random.default_rng(42)

    for _ in range(500):

        n_bins = int(
            rng.integers(1, 50)
        )

        n_taxa = int(
            rng.integers(1, 100)
        )

        bins = []

        for _ in range(n_bins):

            n_present = int(
                rng.integers(
                    0,
                    min(n_taxa, 20) + 1,
                )
            )

            ids = rng.choice(
                np.arange(1, n_taxa + 1),
                size=n_present,
                replace=False,
            )

            counts = rng.integers(
                1,
                1000,
                size=n_present,
            )

            bins.append(
                {
                    int(t): int(c)
                    for t, c in zip(ids, counts)
                }
            )

        result = encode_sequence_bins(bins)

        expected_taxids = np.array(
            sorted(
                {
                    t
                    for d in bins
                    for t in d
                }
            ),
            dtype=np.int64,
        )

        expected_counts = np.zeros(
            (n_bins, len(expected_taxids)),
            dtype=np.float32,
        )

        expected_totals = np.zeros(
            n_bins,
            dtype=np.float32,
        )

        # Reference implementation using V4 operations.

        for b, d in enumerate(bins):

            if not d:
                continue

            tids = np.fromiter(
                d.keys(),
                dtype=np.int64,
            )

            vals = np.fromiter(
                d.values(),
                dtype=np.float32,
            )

            idx = np.searchsorted(
                expected_taxids,
                tids,
            )

            expected_counts[b, idx] = vals

            expected_totals[b] = vals.sum(
                dtype=np.float32
            )

        np.testing.assert_array_equal(
            result.taxids,
            expected_taxids,
        )

        np.testing.assert_array_equal(
            result.counts,
            expected_counts,
        )

        np.testing.assert_array_equal(
            result.totals,
            expected_totals,
        )