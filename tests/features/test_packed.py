import os
import pytest
import numpy as np
import pandas as pd
import torch

from perseus.features import features as f
from perseus.features import processing as p
from perseus.features.batching import PackedEncoder
from perseus.utils import io_utils as io


# ============================================================
# Synthetic taxonomy fixture
# ============================================================

def fixture(mp, n=150):

    ranks = tuple(p.CANONICAL_RANKS)

    ids = list(range(101, 101 + n))

    lines = {
        t: [1, 2, 3, 4, 5, t // 4, t]
        for t in ids
    }

    maps = {
        t: dict(zip(ranks, path))
        for t, path in lines.items()
    }

    # Include missing ranks.

    for t in ids[::3]:
        maps[t]["order"] = None

    # Raw merged taxid and taxid zero.

    maps[999] = maps[101].copy()
    maps[0] = {}

    maps[102]["species"] = 101

    raw = sorted(maps)

    lut = f.TaxonomyLookup(
        ranks,

        np.asarray(
            raw,
            dtype=np.int64,
        ),

        np.array(
            [
                [
                    maps[t].get(r) or -1
                    for r in ranks
                ]
                for t in raw
            ],
            dtype=np.int64,
        ),

        np.array(
            [
                6 if t in lines else -1
                for t in raw
            ],
            dtype=np.int8,
        ),
    )

    mp.setattr(
        p.globals,
        "_shared_lineage_map",
        lines,
    )

    mp.setattr(
        p.globals,
        "_shared_canonical_map",
        maps,
    )

    mp.setattr(
        p.globals,
        "_shared_tax_context",
        {
            "normalization": {
                **{
                    t: t
                    for t in raw
                },
                999: 101,
            }
        },
    )

    mp.setattr(
        p,
        "_cached_true_rank_tuple",
        lambda t: tuple(
            maps[t].get(r)
            for r in ranks
        ),
    )

    mp.setattr(
        p,
        "get_worker_taxonomy_lookup",
        lambda ranks: lut,
    )

    return lut


# ============================================================
# Synthetic Kraken2 records
# ============================================================

def sample():

    strings = [
        "101:6 999:6 102:15",
        "0:10 103:10 104:32",
        "101:1",
        "103:31",

        " ".join(
            f"{t}:12"
            for t in range(101, 171)
        ),

        "999:15 101:12",
        "105:36 101:1",
    ]

    return pd.DataFrame(
        [
            (
                "C",
                str(i),
                1000,
                s,
                "101",
            )
            for i, s in enumerate(strings)
        ],

        columns=[
            "Classified",
            "ID",
            "Length",
            "Kmers",
            "Taxonomy",
        ],
    )


# ============================================================
# V7 versus V8 equivalence
# ============================================================

def test_v8_equivalence(monkeypatch):

    fixture(monkeypatch)

    data = sample()

    for training in (
        True,
        False,
    ):

        for limit in (
            None,
            2,
        ):

            opts = dict(
                bin_size=10,
                is_training=training,
                max_bins_per_seq=limit,
            )

            monkeypatch.setenv(
                "PERSEUS_PACKED_BATCH",
                "0",
            )

            expected = list(
                p.process_chunk_iter(
                    data,
                    **opts,
                )
            )

            assert expected

            for size, pairs in [
                (1, 50000),
                (3, 100),
                (128, 131072),
            ]:

                monkeypatch.setenv(
                    "PERSEUS_PACKED_BATCH",
                    str(size),
                )

                monkeypatch.setenv(
                    "PERSEUS_PACKED_PAIRS",
                    str(pairs),
                )

                actual = list(
                    p.process_chunk_iter(
                        data,
                        **opts,
                    )
                )

                assert actual == expected


# ============================================================
# Verify fallback behavior
# ============================================================

def test_missing_flush(monkeypatch):

    lut = fixture(monkeypatch)

    enc = PackedEncoder(
        lut,
        False,
        128,
    )

    inputs = [
        ([101], {})
    ]

    truth = (None,) * 7

    assert not list(
        enc.submit(
            "ok",
            101,
            [{101: 2}],
            [101],
            inputs,
            truth,
        )
    )

    it = enc.submit(
        "bad",
        101,
        [{98765: 2}],
        [101],
        inputs,
        truth,
    )

    # Previous sequence must be emitted before fallback.

    assert next(it)["seq_id"] == "ok"

    try:

        next(it)

    except StopIteration as end:

        assert end.value is False

    else:

        raise AssertionError(
            "Expected V7 fallback"
        )


# ============================================================
# Verify serialized shard equality
# ============================================================

def test_saved_shards(
    monkeypatch,
    tmp_path,
):

    fixture(monkeypatch)

    monkeypatch.setattr(
        io.globals,
        "_shared_out_dir",
        str(tmp_path),
    )

    monkeypatch.setattr(
        io.globals,
        "_shared_manifest_paths",
        None,
    )

    monkeypatch.setattr(
        io,
        "_next_worker_part_name",
        lambda ext: "test.pt",
    )

    def run(size):

        monkeypatch.setenv(
            "PERSEUS_PACKED_BATCH",
            str(size),
        )

        monkeypatch.setenv(
            "PERSEUS_PACKED_PAIRS",
            "131072",
        )

        return list(
            p.process_chunk_iter(
                sample(),
                bin_size=10,
                numpy_bins=True,
            )
        )

    old = run(0)
    new = run(128)

    assert len(old) == len(new) > 70

    for target in (
        0,
        16,
    ):

        for start in range(
            0,
            len(old),
            13,
        ):

            def shard(rows):

                io._write_rows_streaming_shards(
                    rows[start:start + 13],
                    target_length=target,
                )

                return torch.load(
                    tmp_path / "test.pt",
                    weights_only=True,
                )

            a = shard(old)
            b = shard(new)

            assert a.keys() == b.keys()

            for k, v in a.items():

                if torch.is_tensor(v):

                    torch.testing.assert_close(
                        b[k],
                        v,
                        rtol=0,
                        atol=0,
                    )

                else:

                    assert b[k] == v


# ============================================================
# Verify actual cross-sequence batching
# ============================================================

def test_cross_sequence_batch(monkeypatch):

    fixture(monkeypatch)

    monkeypatch.setenv(
        "PERSEUS_PACKED_BATCH",
        "128",
    )

    monkeypatch.setenv(
        "PERSEUS_PACKED_PAIRS",
        "131072",
    )

    sizes = []

    original = PackedEncoder.flush

    def track(self):

        if self.pending:

            sizes.append(
                len(self.pending)
            )

        yield from original(self)

    monkeypatch.setattr(
        PackedEncoder,
        "flush",
        track,
    )

    rows = list(
        p.process_chunk_iter(
            sample(),
            bin_size=10,
        )
    )

    assert rows

    assert sizes == [6]

@pytest.mark.parametrize("backend", [
    "numpy",
    pytest.param("native", marks=pytest.mark.native),
    pytest.param("cuda", marks=pytest.mark.cuda),
])
def test_expanded_execution(monkeypatch, backend):
    from perseus.features import batching

    if backend != "numpy" and os.getenv("PERSEUS_TEST_" + backend.upper()) != "1":
        pytest.skip("Enable after building the requested extension")
    fixture(monkeypatch)
    expected = list(p.process_chunk_iter(sample(), bin_size=10))
    called = []
    factory = batching.create_evaluator

    def observe(mode, lookup):
        evaluate = factory(mode, lookup)

        def run(*args, **kwargs):
            called.append(mode)
            return evaluate(*args, **kwargs)

        return run

    monkeypatch.setattr(batching, "create_evaluator", observe)
    monkeypatch.setenv("PERSEUS_PACKED_BACKEND", backend)
    monkeypatch.setenv("PERSEUS_BATCH_POLICY", "expanded")
    actual = list(p.process_chunk_iter(sample(), bin_size=10))
    assert expected and actual == expected
    assert set(called) == {backend}
