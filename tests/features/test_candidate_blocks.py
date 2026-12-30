import numpy as np

from perseus.features import features as f
from perseus.utils.constants import CANONICAL_RANKS


def test_candidate_blocks_match_scalar():

    ranks = tuple(CANONICAL_RANKS)

    rng = np.random.default_rng(42)

    for n_bins, n_taxa in [
        (0, 0),
        (3, 0),
        (16, 21),
        (1024, 32),
    ]:

        # ====================================================
        # Construct synthetic encoded spatial bins.
        # ====================================================

        ids = np.arange(
            1,
            n_taxa + 1,
        )

        counts = rng.integers(
            0,
            100,
            (n_bins, n_taxa),
        ).astype(np.float32)

        # Include empty bins.
        counts[::7] = 0

        encoded = f.EncodedSequenceBins(
            ids,
            counts,
            counts.sum(axis=1),
        )

        # ====================================================
        # Construct synthetic taxonomy information.
        # ====================================================

        ancestors = np.full(
            (n_taxa, len(ranks)),
            -1,
            dtype=np.int64,
        )

        ancestors[:, -2] = (
            ids // 3 + 100
        )

        ancestors[:, -1] = ids

        at_rank = np.zeros_like(
            ancestors,
            dtype=bool,
        )

        at_rank[::2, -2] = True
        at_rank[:, -1] = True

        taxonomy = f.SequenceTaxonomy(
            ranks,
            ids,
            ancestors,
            at_rank,
        )

        # ====================================================
        # Construct candidate lineages.
        #
        # Include missing ranks and candidates whose leaf
        # taxids are absent from the encoded sequence.
        # ====================================================

        inputs = [
            (
                [100 + i // 3, i],
                {
                    ranks[-2]: (
                        100 + i // 3
                        if i % 5
                        else None
                    ),
                    ranks[-1]: i,
                },
            )
            for i in range(1, 67)
        ]

        # ====================================================
        # Test different candidate block sizes.
        # ====================================================

        for size in (
            0,
            1,
            2,
            3,
            21,
            66,
        ):

            actual = list(
                f.iter_candidate_features(
                    encoded,
                    taxonomy,
                    inputs[:size],
                )
            )

            assert len(actual) == size

            # ================================================
            # Compare every candidate against V1.
            # ================================================

            for row, (lineage, mapping) in zip(
                actual,
                inputs,
            ):

                ctx = f.prepare_candidate_context(
                    taxonomy,
                    lineage,
                    mapping,
                )

                expected = (
                    f.compute_encoded_sequence_features(
                        encoded,
                        ctx,
                    )
                )

                assert row.dtype == expected.dtype

                np.testing.assert_array_equal(
                    row,
                    expected,
                )