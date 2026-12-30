import sqlite3

from ete3 import NCBITaxa

from perseus.features import tax_precompute as tp


def test_batched_taxonomy(monkeypatch):

    # ========================================================
    # Construct an isolated ETE3 database.
    # ========================================================

    ncbi = NCBITaxa.__new__(NCBITaxa)

    db = ncbi.db = sqlite3.connect(
        ":memory:"
    )

    monkeypatch.setattr(
        tp.globals,
        "NCBI",
        ncbi,
    )

    try:

        db.executescript(
            """
            CREATE TABLE species (
                taxid INTEGER PRIMARY KEY,
                rank TEXT,
                track TEXT
            );

            CREATE TABLE merged (
                taxid_old INTEGER,
                taxid_new INTEGER
            );

            INSERT INTO species VALUES
                (1, 'no rank', '1'),
                (2, 'domain', '2,1'),
                (3, 'genus', '3,2,1'),
                (4, 'subgenus', '4,3,2,1'),
                (5, 'species', '5,4,3,2,1'),
                (6, 'strain', '6,5,4,3,2,1');

            INSERT INTO merged VALUES
                (99, 5);
            """
        )

        # ====================================================
        # Include ordinary, merged, missing, zero,
        # and duplicate taxids.
        # ====================================================

        ids = [
            6,
            5,
            4,
            99,
            999,
            0,
            5,
        ]

        # ====================================================
        # Compare against original scalar implementation.
        # ====================================================

        expected = [
            tp.fetch_feature_maps(t)
            for t in ids
        ]

        actual = tp.fetch_feature_maps_batch(
            ids
        )

        assert actual == expected

        # ====================================================
        # Empty input.
        # ====================================================

        assert tp.fetch_feature_maps_batch([]) == []

        # ====================================================
        # Verify batched SQL query count for valid taxids.
        # ====================================================

        queries = []

        db.set_trace_callback(
            queries.append
        )

        actual_valid = (
            tp.fetch_feature_maps_batch(
                ids[:3]
            )
        )

        assert actual_valid == expected[:3]

        # One query for lineages.
        # One query for ranks.
        assert len(queries) == 2

    finally:

        db.close()