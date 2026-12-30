"""Optional packed batching policies. Keep the existing evaluator and row writer."""
from collections import Counter
from dataclasses import replace
import json
import os
import sys

import numpy as np

from .packed import PackedEncoder


def _extend(lookup, raw_ids):
    """Add observation-only rows using the same metadata as the scalar path."""
    missing = sorted(set(raw_ids).difference(lookup.row_by_taxid))
    if not missing:
        return lookup
    from .features import _get_taxonomy_arrays
    ids = np.asarray(missing, dtype=np.int64)
    ancestors, ranks = _get_taxonomy_arrays(ids, lookup.canonical_ranks, lookup)
    # This private table is used only by the packed encoder. Keep sorted order.
    all_ids = np.concatenate((lookup.taxids, ids))
    order = np.argsort(all_ids)
    return replace(
        lookup, taxids=all_ids[order],
        ancestor_table=np.concatenate((lookup.ancestor_table, ancestors))[order],
        rank_idx=np.concatenate((lookup.rank_idx, ranks))[order],
    )


def configure(lookup, numpy_bins, normalization):
    backend = os.getenv(
        "PERSEUS_PACKED_BACKEND",
        "numpy",
    ).strip().lower()

    # Use the optimized batching policy by default for CUDA.
    default_policy = "expanded" if backend == "cuda" else "legacy"

    policy = os.getenv(
        "PERSEUS_BATCH_POLICY",
        default_policy,
    ).strip().lower()

    if policy == "legacy":
        return PackedEncoder.configured(
            lookup,
            numpy_bins,
        )

    if policy not in ("audit", "expanded"):
        raise ValueError(
            "PERSEUS_BATCH_POLICY must be "
            "legacy, audit or expanded"
        )

    # Backend-specific batch capacities.
    if backend == "cuda":
        default_batch = 1024
        default_pairs = 1_048_576
    else:
        default_batch = 128
        default_pairs = 131_072

    size = int(
        os.getenv(
            "PERSEUS_PACKED_BATCH",
            str(default_batch),
        )
    )

    pair_limit = int(
        os.getenv(
            "PERSEUS_PACKED_PAIRS",
            str(default_pairs),
        )
    )

    # Explicitly disable packed processing.
    if size == 0:
        return None

    if size < 0:
        raise ValueError(
            "PERSEUS_PACKED_BATCH must be non-negative"
        )

    if pair_limit <= 0:
        raise ValueError(
            "PERSEUS_PACKED_PAIRS must be positive"
        )

    if lookup is None:
        raise ValueError(
            "Packed batching requires a taxonomy lookup"
        )

    return BatchEncoder(
        lookup,
        numpy_bins,
        size,
        pair_limit,
        normalization,
        policy,
    )


class BatchEncoder(PackedEncoder):
    def __init__(self, lookup, numpy_bins, size, limit, raw_ids, policy):
        self.policy = policy
        self.original_index = lookup.row_by_taxid
        table = _extend(lookup, raw_ids) if policy == "expanded" else lookup
        super().__init__(table, numpy_bins, size, limit)
        self.stats = Counter()
        self.extra_rows = len(table.taxids) - len(lookup.taxids)
        self.reason = "end"

    def flush(self):
        if self.pending:
            self.stats["batches"] += 1
            self.stats["flush_" + self.reason] += 1
            self.stats["records"] += len(self.pending)
            self.stats["pairs"] += self.pairs
        yield from super().flush()

    def _fallback(self, reason, count):
        self.stats["reject_" + reason] += 1
        self.stats["fallback_sequences"] += 1
        self.stats["fallback_candidates"] += count
        self.reason = "fallback"
        yield from self.flush()
        self.reason = "end"
        return False

    def submit(self, seq_id, true_tax, bins, tids, inputs, truth):
        n = len(tids)
        if n != len(inputs):
            raise ValueError("Candidate and input lengths differ")
        sizes = [len(d) for d in bins]
        observations = sum(sizes)
        work = observations * n
        if not work or not all(sizes):
            return (yield from self._fallback("empty", n))
        if work > self.pair_limit:
            self.stats["over_budget"] += 1
            if self.policy == "audit" or observations > self.pair_limit:
                return (yield from self._fallback("pair_limit", n))
        if any(sum(d.values()) > 2**24 for d in bins):
            return (yield from self._fallback("precision", n))
        if any(type(v) is not int or v <= 0 for d in bins for v in d.values()):
            return (yield from self._fallback("counts", n))
        index = self.lookup.row_by_taxid
        try:
            obs = [index[t] for d in bins for t in d]
        except KeyError:
            return (yield from self._fallback("observed_id", n))
        # Added rows must never make an unknown candidate eligible.
        try:
            if self.extra_rows and any(t not in self.original_index for t in tids):
                return (yield from self._fallback("candidate_id", n))
            candidates = [index[t] for t in tids]
        except KeyError:
            return (yield from self._fallback("candidate_id", n))
        counts = [v for d in bins for v in d.values()]
        leaves = [int(lineage[-1]) for lineage, _ in inputs]
        labels = [-1 if t is None else t for t in truth]
        self.stats["packed_sequences"] += 1
        self.stats["packed_candidates"] += n
        width = self.pair_limit // observations
        if width < n:
            self.stats["split_sequences"] += 1
        for start in range(0, n, width):
            stop = min(n, start + width)
            cost = (stop - start) * observations
            if len(self.pending) >= self.batch_size or self.pairs + cost > self.pair_limit:
                self.reason = "size" if len(self.pending) >= self.batch_size else "pairs"
                yield from self.flush()
                self.reason = "end"
            self.pending.append((seq_id, true_tax, sizes, obs, counts,
                                 candidates[start:stop], leaves[start:stop], labels))
            self.pairs += cost
        return True

    def report(self):
        print("PERSEUS_BATCH " + json.dumps(dict(
            policy=self.policy, extra_rows=self.extra_rows, **self.stats
        ), sort_keys=True), file=sys.stderr, flush=True)
