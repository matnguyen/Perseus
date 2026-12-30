import numpy as np

from perseus.features import features as f


def test_candidate_index():

    ranks = (
        "genus",
        "species",
    )

    ids = np.array(
        [11, 12, 21],
        dtype=np.int64,
    )

    table = np.array(
        [
            [10, 11],
            [10, 12],
            [-1, 21],
        ],
        dtype=np.int64,
    )

    lookup = f.TaxonomyLookup(
        ranks,
        ids,
        table,
        np.ones(
            3,
            dtype=np.int8,
        ),
    )

    # ========================================================
    # Candidate lineage and canonical mappings.
    # ========================================================

    maps = {
        11: (
            [10, 11],
            {
                "genus": 10,
                "species": 11,
            },
        ),
        12: (
            [10, 12],
            {
                "genus": 10,
                "species": 12,
            },
        ),
        21: (
            [21],
            {
                "species": 21,
            },
        ),
    }

    bins = f.encode_sequence_bins(
        [
            {11: 2, 12: 5},
            {},
            {11: 1},
        ]
    )

    taxonomy = f.prepare_sequence_taxonomy(
        bins.taxids,
        ranks,
        lookup,
    )

    # ========================================================
    # Test scalar fallback, indexed evaluation and
    # multiple candidate blocks.
    # ========================================================

    for n in (
        2,
        8,
        66,
    ):

        tids = (
            [21, 12, 11] * 22
        )[:n]

        pairs = [
            maps[t]
            for t in tids
        ]

        rows, labels = f.candidate_metadata(
            tids,
            pairs,
            (None, 11),
            lookup,
            ranks,
        )

        assert (rows is None) == (n < 8)

        # Missing ranks must not match each other.

        assert labels == [
            [
                0,
                int(t == 11),
            ]
            for t in tids
        ]

        # ====================================================
        # Compare against V6 candidate feature computation.
        # ====================================================

        expected = list(
            f.iter_candidate_features(
                bins,
                taxonomy,
                pairs,
            )
        )

        actual = list(
            f.iter_candidate_features(
                bins,
                taxonomy,
                pairs,
                ancestor_rows=rows,
            )
        )

        np.testing.assert_array_equal(
            actual,
            expected,
        )