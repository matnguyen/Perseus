"""Optional packed batching policies. Keep the existing evaluator and row writer."""

import json
import sys
from collections import Counter
from dataclasses import replace

import numpy as np

from .backends.native_backend import evaluate_native
from .backends.numpy_backend import evaluate
from .backends.packed import pack
from .config import resolve_config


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
        lookup,
        taxids=all_ids[order],
        ancestor_table=np.concatenate((lookup.ancestor_table, ancestors))[order],
        rank_idx=np.concatenate((lookup.rank_idx, ranks))[order],
    )


def configure(lookup, numpy_bins, normalization, config=None):
    config = config or resolve_config()
    if config.backend == "cpu":
        return None
    if lookup is None:
        raise ValueError("Packed batching requires a taxonomy lookup")
    return PackedEncoder(
        lookup,
        numpy_bins,
        config.batch_size,
        config.pair_limit,
        normalization,
        config.policy,
        backend=config.backend,
        diagnostics=config.diagnostics,
    )


def create_evaluator(mode, lookup):
    if mode == "cuda":
        from .backends.cuda_backend import CudaEvaluator

        return CudaEvaluator(lookup)
    if mode == "native":
        return evaluate_native
    if mode == "numpy":
        return evaluate
    raise ValueError(f"Unknown packed backend {mode!r}")


class PackedEncoder:
    """Keep output ordered across split records, partial batches and fallback."""

    @classmethod
    def configured(cls, lookup, numpy_bins):
        return configure(lookup, numpy_bins, {})

    def __init__(
        self,
        lookup,
        numpy_bins,
        batch_size,
        pair_limit=131072,
        raw_ids=(),
        policy="legacy",
        *,
        backend=None,
        diagnostics=False,
    ):
        if batch_size < 1 or pair_limit < 1:
            raise ValueError("Batch size and pair limit must be positive")
        if backend is None:
            selected = resolve_config(batch_size=batch_size)
            backend = selected.backend
        self.diagnostics = diagnostics
        self.batch_size = batch_size
        self.pair_limit = pair_limit
        self.numpy_bins = numpy_bins
        self.pending = []
        self.pairs = 0
        self.policy = policy
        self.original_index = lookup.row_by_taxid
        table = _extend(lookup, raw_ids) if policy == "expanded" else lookup
        self.lookup = table
        self.evaluate = create_evaluator(backend, table)
        self.stats = Counter()
        self.extra_rows = len(table.taxids) - len(lookup.taxids)
        self.reason = "end"

    def flush(self):
        if self.pending:
            self.stats["batches"] += 1
            self.stats["flush_" + self.reason] += 1
            self.stats["records"] += len(self.pending)
            self.stats["pairs"] += self.pairs

        if not self.pending:
            return

        records = self.pending

        self.pending = []

        self.pairs = 0

        batch = pack(records)

        out, ptr, labels = self.evaluate(
            batch,
            self.lookup,
        )

        k = 0

        # Restore original sequence and candidate ordering.

        for record in records:
            for idx in record[5]:
                matrix = out[ptr[k] : ptr[k + 1]]

                yield {
                    "seq_id": record[0],
                    "true_taxon": record[1],
                    "taxon": int(self.lookup.taxids[idx]),
                    "labels_per_rank": (labels[k].tolist()),
                    "bins": (matrix.copy() if self.numpy_bins else matrix.tolist()),
                }

                k += 1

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
            if self.policy != "expanded" or observations > self.pair_limit:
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
            self.pending.append(
                (
                    seq_id,
                    true_tax,
                    sizes,
                    obs,
                    counts,
                    candidates[start:stop],
                    leaves[start:stop],
                    labels,
                )
            )
            self.pairs += cost
        return True

    def report(self):
        print(
            "PERSEUS_BATCH "
            + json.dumps(
                dict(policy=self.policy, extra_rows=self.extra_rows, **self.stats), sort_keys=True
            ),
            file=sys.stderr,
            flush=True,
        )
