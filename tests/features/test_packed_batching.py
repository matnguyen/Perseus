from perseus.features import taxonomy as tax_module
import os
from unittest.mock import patch

import numpy as np

from perseus.features import features as f
from perseus.features.packed_batching import BatchEncoder


def drain(it, rows):
    while True:
        try:
            rows.append(next(it))
        except StopIteration as end:
            return end.value


def fixture():
    ranks = tuple("abcdefg")
    table = np.array([[1, 2, 3, 4, 5, 6, t] for t in range(10, 16)], np.int64)
    return f.TaxonomyLookup(ranks, table[:, -1].copy(), table,
                            np.full(6, 6, np.int8))


def test_raw_and_split():
    lut = fixture()
    tids = lut.taxids.tolist()
    truth = lut.ancestor_table[0].tolist()
    inputs = [(r.tolist(), dict(zip(lut.canonical_ranks, r)))
              for r in lut.ancestor_table]
    bins = [{99: 7, 10: 3}, {99: 1}]
    # Alias shares ancestry with 10 but must not count as a leaf hit for 10.
    with patch.object(tax_module, "_cached_taxid_metadata", return_value=(tuple(truth), 6)), \
            patch.dict(os.environ, PERSEUS_PACKED_BACKEND="numpy"):
        enc = BatchEncoder(lut, True, 128, 7, {99: 10}, "expanded")
        rows = []
        assert drain(enc.submit("a", 10, bins, tids, inputs, truth), rows)
        rows.extend(enc.flush())
        encoded = f.encode_sequence_bins(bins)
        tax = f.prepare_sequence_taxonomy(encoded.taxids, lut.canonical_ranks, lut)
        expected = list(f.iter_candidate_features(encoded, tax, inputs))
        assert [r["taxon"] for r in rows] == tids
        for r, x, pred in zip(rows, expected, lut.ancestor_table, strict=True):
            np.testing.assert_array_equal(r["bins"], x)
            np.testing.assert_array_equal(r["labels_per_rank"], pred == truth)
        assert enc.stats["split_sequences"] == 1
        assert enc.stats["batches"] == 3
        assert 99 not in lut.row_by_taxid
        assert not drain(enc.submit("b", 10, bins, [99], [inputs[0]], truth), [])
        assert enc.stats["reject_candidate_id"] == 1


def test_rejection_order():
    with patch.dict(os.environ, PERSEUS_PACKED_BACKEND="numpy"):
        enc = BatchEncoder(fixture(), False, 2, 3, {}, "audit")
        rows = []
        def submit(name, bins):
            return drain(enc.submit(name, 10, bins, [10], [([10], {})], [None]*7), rows)
        assert submit("first", [{10: 1}])
        assert not submit("unknown", [{99: 1}])
        assert [r["seq_id"] for r in rows] == ["first"]
        assert enc.stats["flush_fallback"] == 1
        for reason, bins in [("pair_limit", [{10: 1}]*4), ("empty", [{}]),
                             ("counts", [{10: 0.5}]), ("precision", [{10: 2**24+1}])]:
            assert not submit(reason, bins)
            assert enc.stats["reject_"+reason] == 1
        assert enc.stats["fallback_sequences"] == 5
