from perseus.features import taxonomy as tax_module
from unittest.mock import patch

import numpy as np
import pandas as pd

from perseus.features import features as f
from perseus.features import processing as p


def test_taxonomy_reused_only_within_one_sequence(monkeypatch):
    ranks = tuple(p.CANONICAL_RANKS)

    ancestors = np.full(
        (3, len(ranks)),
        -1,
        dtype=np.int64,
    )

    ancestors[:, -2:] = [
        [10, 11],
        [10, 12],
        [20, 21],
    ]

    lookup = f.TaxonomyLookup(
        ranks,
        np.array([11, 12, 21]),
        ancestors,
        np.full(
            3,
            len(ranks) - 1,
            dtype=np.int8,
        ),
    )

    lineages = {
        11: [10, 11],
        12: [10, 12],
        21: [20, 21],
    }

    maps = {
        k: dict(zip(ranks[-2:], v))
        for k, v in lineages.items()
    }

    monkeypatch.setattr(
        p.globals,
        "_shared_lineage_map",
        lineages,
    )

    monkeypatch.setattr(
        p.globals,
        "_shared_canonical_map",
        maps,
    )

    monkeypatch.setattr(
        p,
        "_cached_true_rank_tuple",
        lambda t: (None,) * len(ranks),
    )

    monkeypatch.setattr(
        p,
        "get_worker_taxonomy_lookup",
        lambda ranks: lookup,
    )

    monkeypatch.setattr(
        p,
        "normalize_taxid",
        int,
    )

    chunk = pd.DataFrame(
        [
            ("C", "a", 100, "12:40 11:60", 11),
            ("C", "b", 100, "11:40 21:60", 21),
            ("C", "skip", 100, "99:100", 11),
        ],
        columns=[
            "Classified",
            "ID",
            "Length",
            "Kmers",
            "Taxonomy",
        ],
    )

    with patch.object(
        tax_module,
        "_get_taxonomy_arrays",
        wraps=f._get_taxonomy_arrays,
    ) as calls:

        rows = list(
            p.process_chunk_iter(
                chunk,
                bin_size=50,
            )
        )

        assert calls.call_count == 2

    assert [
        (r["seq_id"], r["taxon"])
        for r in rows
    ] == [
        ("a", 11),
        ("a", 12),
        ("b", 21),
        ("b", 11),
    ]

    bins = {
        "a": [{12: 40, 11: 10}, {11: 50}],
        "b": [{11: 40, 21: 10}, {21: 50}],
    }

    for row in rows:

        t = row["taxon"]

        expected = f.compute_sequence_bin_features(
            bins[row["seq_id"]],
            lineages[t],
            ranks,
            maps[t],
            lookup,
        )

        np.testing.assert_array_equal(
            row["bins"],
            expected,
        )