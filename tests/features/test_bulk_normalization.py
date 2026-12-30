from perseus.commands import extract


def test_bulk_normalization(tmp_path):

    class DB:

        def get_lineage_translator(
            self,
            ids,
        ):

            return {
                t: [1, t]
                for t in ids
                if t in (3, 5)
            }

        def get_lineage(
            self,
            tid,
        ):

            if tid == 99:
                return [1, 5]

            if tid == 999:
                raise ValueError("missing")

            raise AssertionError(tid)

    path = tmp_path / "kraken.tsv"

    path.write_text(
        "C\tr1\t3\t20\t99:6 5:6 999:4 0:4\n"
    )

    rows = set()

    raw = extract.collect_unique_taxids(
        path,
        raw=True,
        row_ids=rows,
    )

    lookup = extract.build_normalization_map(
        raw | rows,
        DB(),
    )

    # Sequence assignment is collected separately.

    assert rows == {3}

    # Raw evidence is preserved.

    assert raw == {
        0,
        5,
        99,
        999,
    }

    # Validate live, merged, missing and zero taxids.

    assert lookup == {
        0: 0,
        3: 3,
        5: 5,
        99: 5,
        999: 999,
    }

    # Only normalized k-mer evidence should enter
    # feature taxonomy precomputation.

    assert {
        lookup[t]
        for t in raw
    } == {
        0,
        5,
        999,
    }


def test_bulk_normalization_query_count():

    class DB:

        def __init__(self):
            self.bulk_calls = 0

        def get_lineage_translator(
            self,
            ids,
        ):

            self.bulk_calls += 1

            return {
                t: [1, t]
                for t in ids
            }

        def get_lineage(
            self,
            tid,
        ):

            raise AssertionError(
                "Unexpected scalar taxonomy lookup"
            )

    db = DB()

    ids = range(1, 12929)

    lookup = extract.build_normalization_map(
        ids,
        db,
    )

    assert len(lookup) == 12928

    assert db.bulk_calls == 26

    assert all(
        lookup[t] == t
        for t in ids
    )