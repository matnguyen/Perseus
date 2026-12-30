import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

import perseus.utils.globals as globals
from perseus.utils.tax_utils import (
    canonicalize_rank,
    get_canonical_taxid_for_rank,
    get_taxid_rank_raw,
)

logger = logging.getLogger(__name__)
from .encoding import _to_unique_taxids
@lru_cache(maxsize=128)
def _cached_rank_helpers(
    canonical_ranks_key: tuple,
):
    rank_index = {
        rank: i
        for i, rank in enumerate(
            canonical_ranks_key
        )
    }

    rank_arange = np.arange(
        len(canonical_ranks_key),
        dtype=np.int8,
    )

    canonical_set = frozenset(
        canonical_ranks_key
    )

    return (
        rank_index,
        rank_arange,
        canonical_set,
    )


@lru_cache(maxsize=400_000)
def _cached_taxid_metadata(
    tid: int,
    canonical_ranks_key: tuple,
    canonical_map_obj_id: int,
    ncbi_obj_id: int,
    rank_map_obj_id: int,
):
    """
    Return:
        ancestor_row
        rank_idx

    Normally all information comes from precomputed shared maps,
    so no ETE query occurs in the extraction hot path.
    """

    rank_index, _, _ = _cached_rank_helpers(
        canonical_ranks_key
    )

    canonical_map = (
        globals._shared_canonical_map
        if globals._shared_canonical_map
        is not None
        else {}
    )

    ancs = canonical_map.get(tid)

    if ancs is None:
        ancs = get_canonical_taxid_for_rank(
            tid,
            list(canonical_ranks_key),
            globals.NCBI,
        )

    ancestor_row = tuple(
        (
            int(ancs[rank])
            if ancs.get(rank) is not None
            else -1
        )
        for rank in canonical_ranks_key
    )

    # Prefer rank precomputed by the driver.
    rank_idx_map = getattr(
        globals,
        "_shared_rank_idx_map",
        None,
    )

    if (
        rank_idx_map is not None
        and tid in rank_idx_map
    ):
        rank_idx = int(
            rank_idx_map[tid]
        )

    else:
        raw_rank = get_taxid_rank_raw(
            tid
        )

        canonical_rank = canonicalize_rank(
            raw_rank
        )

        rank_idx = rank_index.get(
            canonical_rank,
            -1,
        )

    return ancestor_row, rank_idx


@dataclass(slots=True)
class TaxonomyLookup:

    canonical_ranks: tuple

    taxids: np.ndarray

    ancestor_table: np.ndarray

    rank_idx: np.ndarray

    # Precomputed mapping from taxid to numerical row index.
    row_by_taxid: dict = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self):

        self.row_by_taxid = {
            tid: i
            for i, tid in enumerate(
                self.taxids.tolist()
            )
        }


def candidate_metadata(
    taxids,
    candidates,
    truth,
    lookup,
    ranks,
):
    """
    Retrieve candidate ancestor rows and construct rank labels.

    Parameters
    ----------
    taxids : list[int]
        Normalized candidate taxids in output order.

    candidates : list
        Candidate (lineage, canonical mapping) pairs.

    truth : tuple
        Reference taxids at canonical ranks.

    lookup : TaxonomyLookup or None
        Precomputed taxonomy arrays.

    ranks : sequence
        Canonical taxonomic ranks.

    Returns
    -------
    tuple
        Candidate ancestor matrix or None, and rank labels.
    """

    if len(taxids) != len(candidates):

        raise ValueError(
            "Candidate and taxid counts differ"
        )

    # ========================================================
    # Vectorized path for candidate-rich sequences.
    # ========================================================

    if (
        lookup is not None
        and len(taxids) >= 8
        and lookup.canonical_ranks == tuple(ranks)
    ):

        try:

            positions = [
                lookup.row_by_taxid[t]
                for t in taxids
            ]

        except KeyError:

            # Preserve the original behavior for taxa missing
            # from the worker's precomputed lookup.
            pass

        else:

            # ------------------------------------------------
            # Gather candidate ancestor rows.
            #
            # Shape: (n_candidates, n_ranks)
            # ------------------------------------------------

            rows = lookup.ancestor_table[
                positions
            ]

            # ------------------------------------------------
            # Convert reference ranks to numerical form.
            #
            # Missing ancestors use the existing -1 sentinel.
            # ------------------------------------------------

            expected = np.asarray(
                [
                    -1 if t is None else t
                    for t in truth
                ],
                dtype=np.int64,
            )

            # ------------------------------------------------
            # Construct all rank labels simultaneously.
            #
            # Missing ancestors must never match each other.
            # ------------------------------------------------

            labels = (
                (rows != -1)
                &
                (rows == expected)
            ).astype(
                np.uint8
            ).tolist()

            return rows, labels

    # ========================================================
    # Scalar fallback for small candidate sets and incomplete
    # taxonomy lookups.
    # ========================================================

    labels = [
        [
            int(
                t is not None
                and t == mapping.get(rank)
            )
            for rank, t in zip(
                ranks,
                truth,
                strict=True,
            )
        ]
        for _, mapping in candidates
    ]

    return None, labels


def build_taxonomy_lookup(
    taxids: Iterable[int],
    canonical_ranks: Sequence[str],
) -> TaxonomyLookup:

    canonical_ranks_key = tuple(
        canonical_ranks
    )

    unique_taxids = _to_unique_taxids(
        taxids
    )

    n_taxa = len(
        unique_taxids
    )

    n_ranks = len(
        canonical_ranks_key
    )

    ancestor_table = np.full(
        (n_taxa, n_ranks),
        -1,
        dtype=np.int64,
    )

    rank_idx = np.full(
        n_taxa,
        -1,
        dtype=np.int8,
    )

    canonical_map_obj_id = id(
        globals._shared_canonical_map
    )

    ncbi_obj_id = id(
        globals.NCBI
    )

    shared_rank_map = getattr(
        globals,
        "_shared_rank_idx_map",
        None,
    )

    rank_map_obj_id = id(
        shared_rank_map
    )

    for i, tid in enumerate(
        unique_taxids
    ):

        ancestor_row, tax_rank_idx = (
            _cached_taxid_metadata(
                int(tid),
                canonical_ranks_key,
                canonical_map_obj_id,
                ncbi_obj_id,
                rank_map_obj_id,
            )
        )

        ancestor_table[i] = (
            ancestor_row
        )

        rank_idx[i] = (
            tax_rank_idx
        )

    return TaxonomyLookup(
        canonical_ranks=canonical_ranks_key,
        taxids=unique_taxids,
        ancestor_table=ancestor_table,
        rank_idx=rank_idx,
    )


# ============================================================
# Per-worker lookup
# ============================================================

_WORKER_TAXONOMY_LOOKUP = None
_WORKER_TAXONOMY_LOOKUP_KEY = None


def get_worker_taxonomy_lookup(
    canonical_ranks,
):
    """
    Build the compact taxonomy lookup once per worker process.
    """

    global _WORKER_TAXONOMY_LOOKUP
    global _WORKER_TAXONOMY_LOOKUP_KEY

    canonical_map = (
        globals._shared_canonical_map
        or {}
    )

    rank_map = getattr(
        globals,
        "_shared_rank_idx_map",
        None,
    )

    key = (
        id(canonical_map),
        len(canonical_map),
        id(rank_map),
        len(rank_map) if rank_map else 0,
        tuple(canonical_ranks),
    )

    if (
        _WORKER_TAXONOMY_LOOKUP is None
        or
        _WORKER_TAXONOMY_LOOKUP_KEY != key
    ):
        _WORKER_TAXONOMY_LOOKUP = (
            build_taxonomy_lookup(
                canonical_map.keys(),
                canonical_ranks,
            )
        )

        _WORKER_TAXONOMY_LOOKUP_KEY = key

        # Lookup now owns compact numerical arrays.
        # Do not also retain a massive Python LRU representation.
        _cached_taxid_metadata.cache_clear()

    return _WORKER_TAXONOMY_LOOKUP


# ============================================================
# Lookup helpers
# ============================================================

def _find_taxid_indices(
    query_taxids: np.ndarray,
    sorted_taxids: np.ndarray,
):
    if sorted_taxids.size == 0:
        return (
            np.zeros(
                len(query_taxids),
                dtype=np.int64,
            ),
            np.zeros(
                len(query_taxids),
                dtype=bool,
            ),
        )

    idx = np.searchsorted(
        sorted_taxids,
        query_taxids,
    )

    safe_idx = np.minimum(
        idx,
        len(sorted_taxids) - 1,
    )

    valid = (
        (idx < len(sorted_taxids))
        &
        (
            sorted_taxids[safe_idx]
            ==
            query_taxids
        )
    )

    return idx, valid


def _get_taxonomy_arrays(
    taxids,
    canonical_ranks_key,
    taxonomy_lookup=None,
):
    n_taxa = len(taxids)
    n_ranks = len(
        canonical_ranks_key
    )

    # ========================================================
    # Fast path: all observed taxids are present in the
    # precomputed worker taxonomy lookup.
    # ========================================================

    if (
        taxonomy_lookup is not None
        and taxonomy_lookup.canonical_ranks
        == canonical_ranks_key
    ):

        index = taxonomy_lookup.row_by_taxid

        try:

            positions = [
                index[t]
                for t in taxids.tolist()
            ]

        except KeyError:

            # Preserve the existing fallback logic for
            # unexpected or unresolved observed taxids.
            pass

        else:

            return (
                taxonomy_lookup.ancestor_table[
                    positions
                ],
                taxonomy_lookup.rank_idx[
                    positions
                ],
            )

    ancestors = np.full(
        (n_taxa, n_ranks),
        -1,
        dtype=np.int64,
    )

    rank_idx = np.full(
        n_taxa,
        -1,
        dtype=np.int8,
    )

    found = np.zeros(
        n_taxa,
        dtype=bool,
    )

    if taxonomy_lookup is not None:

        if (
            taxonomy_lookup.canonical_ranks
            != canonical_ranks_key
        ):
            raise ValueError(
                "taxonomy rank mismatch"
            )

        idx, valid = _find_taxid_indices(
            taxids,
            taxonomy_lookup.taxids,
        )

        if np.any(valid):

            ancestors[valid] = (
                taxonomy_lookup
                .ancestor_table[
                    idx[valid]
                ]
            )

            rank_idx[valid] = (
                taxonomy_lookup
                .rank_idx[
                    idx[valid]
                ]
            )

            found[valid] = True

    # Fallback only for unexpected taxids.
    missing = np.flatnonzero(
        ~found
    )

    if missing.size:

        canonical_map_obj_id = id(
            globals._shared_canonical_map
        )

        ncbi_obj_id = id(
            globals.NCBI
        )

        shared_rank_map = getattr(
            globals,
            "_shared_rank_idx_map",
            None,
        )

        rank_map_obj_id = id(
            shared_rank_map
        )

        for i in missing:

            ancestor_row, own_rank = (
                _cached_taxid_metadata(
                    int(taxids[i]),
                    canonical_ranks_key,
                    canonical_map_obj_id,
                    ncbi_obj_id,
                    rank_map_obj_id,
                )
            )

            ancestors[i] = (
                ancestor_row
            )

            rank_idx[i] = (
                own_rank
            )

    return ancestors, rank_idx


# ============================================================
# Candidate context
# ============================================================

@dataclass(slots=True)
class SequenceTaxonomy:
    canonical_ranks: tuple
    taxids: np.ndarray
    ancestors: np.ndarray
    at_rank: np.ndarray


def prepare_sequence_taxonomy(
    taxids,
    canonical_ranks,
    taxonomy_lookup=None,
):
    """Use sorted, unique taxids in the same order as the encoded columns."""

    ranks = tuple(canonical_ranks)

    _, rank_arange, _ = _cached_rank_helpers(ranks)

    if taxids.size:

        ancestors, rank_idx = _get_taxonomy_arrays(
            taxids,
            ranks,
            taxonomy_lookup,
        )

        at_rank = (
            rank_idx[:, None]
            == rank_arange[None, :]
        )

    else:

        ancestors = np.empty(
            (0, len(ranks)),
            dtype=np.int64,
        )

        at_rank = np.empty(
            ancestors.shape,
            dtype=bool,
        )

    return SequenceTaxonomy(
        ranks,
        taxids,
        ancestors,
        at_rank,
    )


def clear_feature_caches():

    global _WORKER_TAXONOMY_LOOKUP
    global _WORKER_TAXONOMY_LOOKUP_KEY

    _WORKER_TAXONOMY_LOOKUP = None
    _WORKER_TAXONOMY_LOOKUP_KEY = None

    _cached_rank_helpers.cache_clear()
    _cached_taxid_metadata.cache_clear()
