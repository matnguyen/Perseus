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


# ============================================================
# Resampling
# ============================================================

@lru_cache(maxsize=256)
def _resample_plan(T: int, T_target: int):
    positions = np.linspace(
        0.0,
        T - 1,
        T_target,
        dtype=np.float32,
    )

    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, T - 1)

    weight = (
        positions - left.astype(np.float32)
    )[:, None]

    return left, right, weight


def _resample_TN_to_T(
    x_TN: np.ndarray,
    T_target: int,
) -> np.ndarray:

    T, _ = x_TN.shape

    if T_target <= 0 or T == T_target:
        return x_TN

    if T == 1:
        return np.repeat(
            x_TN,
            T_target,
            axis=0,
        )

    x = np.asarray(
        x_TN,
        dtype=np.float32,
    )

    left, right, weight = _resample_plan(
        T,
        T_target,
    )

    return (
        x[left] * (1.0 - weight)
        + x[right] * weight
    ).astype(
        np.float32,
        copy=False,
    )


# ============================================================
# Torch helpers
# ============================================================

def _torch_dtype(name: str) -> torch.dtype:

    name = name.lower()

    if name in (
        "float16",
        "fp16",
        "half",
    ):
        return torch.float16

    if name in (
        "bfloat16",
        "bf16",
    ):
        return torch.bfloat16

    return torch.float32


# ============================================================
# Taxonomy metadata
# ============================================================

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


def _to_unique_taxids(
    taxids: Iterable[int],
) -> np.ndarray:

    if isinstance(taxids, np.ndarray):

        arr = np.asarray(
            taxids,
            dtype=np.int64,
        ).ravel()

    else:

        arr = np.fromiter(
            (int(t) for t in taxids),
            dtype=np.int64,
        )

    if arr.size == 0:
        return np.empty(
            0,
            dtype=np.int64,
        )

    return np.unique(arr)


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
class SequenceFeatureContext:
    canonical_ranks: tuple
    taxids: np.ndarray

    # Stored as float32 specifically so NumPy matrix
    # multiplication can use the fast numeric path.
    support_matrix: np.ndarray
    in_matrix: np.ndarray

    pred_anc_arr: np.ndarray
    leaf: Optional[int]


def _build_predicted_ancestor_array(
    pred_lineage,
    canonical_ranks_key,
    lineage_at_rank=None,
):

    _, _, canonical_set = (
        _cached_rank_helpers(
            canonical_ranks_key
        )
    )

    if lineage_at_rank is None:

        lineage_ranks = (
            globals.NCBI.get_rank(
                pred_lineage
            )
        )

        lineage_at_rank = {
            rank: None
            for rank
            in canonical_ranks_key
        }

        for t in pred_lineage:

            raw = lineage_ranks.get(t)

            canonical = canonicalize_rank(
                raw
            )

            if (
                canonical
                in canonical_set
                and
                lineage_at_rank[
                    canonical
                ]
                is None
            ):
                lineage_at_rank[
                    canonical
                ] = int(t)

    arr = np.full(
        len(canonical_ranks_key),
        -1,
        dtype=np.int64,
    )

    for i, rank in enumerate(
        canonical_ranks_key
    ):

        value = lineage_at_rank.get(
            rank
        )

        if value is not None:
            arr[i] = int(value)

    return arr


def prepare_sequence_feature_context(
    sequence_taxids,
    pred_lineage,
    canonical_ranks,
    lineage_at_rank=None,
    taxonomy_lookup=None,
):

    taxonomy = prepare_sequence_taxonomy(
        _to_unique_taxids(sequence_taxids),
        canonical_ranks,
        taxonomy_lookup,
    )

    return prepare_candidate_context(
        taxonomy,
        pred_lineage,
        lineage_at_rank,
    )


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


def prepare_candidate_context(
    taxonomy,
    pred_lineage,
    lineage_at_rank=None,
):
    """Compare one candidate with the observed taxa without modifying shared arrays."""

    canonical_ranks_key = taxonomy.canonical_ranks
    taxids = taxonomy.taxids

    pred_anc_arr = _build_predicted_ancestor_array(
        pred_lineage,
        canonical_ranks_key,
        lineage_at_rank,
    )

    support_mask = (
        (pred_anc_arr != -1)
        & (taxonomy.ancestors == pred_anc_arr)
    )

    at_node = taxids[:, None] == pred_anc_arr

    in_mask = support_mask & (
        at_node | taxonomy.at_rank
    )

    support_matrix = support_mask.astype(np.float32)
    in_matrix = in_mask.astype(np.float32)

    leaf = (
        int(pred_lineage[-1])
        if pred_lineage
        else None
    )

    return SequenceFeatureContext(
        canonical_ranks=canonical_ranks_key,
        taxids=taxids,
        support_matrix=support_matrix,
        in_matrix=in_matrix,
        pred_anc_arr=pred_anc_arr,
        leaf=leaf,
    )


# ============================================================
# Encode bins ONCE per sequence
# ============================================================

@dataclass(slots=True)
class EncodedSequenceBins:
    taxids: np.ndarray

    # shape:
    #   bins × taxids
    counts: np.ndarray

    # shape:
    #   bins
    totals: np.ndarray


def encode_sequence_bins(
    bins,
    sequence_taxids=None,
):
    """
    Encode spatial bin dictionaries into a dense count matrix.

    Taxid-to-column mapping is constructed once per sequence
    and reused across all spatial bins.

    Parameters
    ----------
    bins : sequence of dict
        Per-bin taxid-to-count mappings.

    sequence_taxids : iterable or None
        Optional predefined taxid ordering. Taxids are
        deduplicated and sorted before encoding.

    Returns
    -------
    EncodedSequenceBins
        Sorted taxids, dense float32 counts and bin totals.
    """

    # ========================================================
    # Determine the sorted unique taxids for this sequence.
    # ========================================================

    if sequence_taxids is None:

        taxid_set = set()

        for bin_counts in bins:

            taxid_set.update(
                int(t)
                for t in bin_counts.keys()
            )

        taxids = np.fromiter(
            taxid_set,
            dtype=np.int64,
            count=len(taxid_set),
        )

        taxids.sort()

    else:

        taxids = _to_unique_taxids(
            sequence_taxids
        )

    n_bins = len(bins)
    n_taxa = len(taxids)

    # ========================================================
    # Allocate output arrays.
    # ========================================================

    X = np.zeros(
        (n_bins, n_taxa),
        dtype=np.float32,
    )

    totals = np.zeros(
        n_bins,
        dtype=np.float32,
    )

    if n_taxa == 0:

        return EncodedSequenceBins(
            taxids=taxids,
            counts=X,
            totals=totals,
        )

    # ========================================================
    # Construct taxid-to-column mapping once per sequence.
    #
    # Use Python integer keys for direct dictionary lookup.
    # ========================================================

    columns = {
        tid: i
        for i, tid in enumerate(
            taxids.tolist()
        )
    }

    # ========================================================
    # Populate the count matrix directly.
    #
    # Avoid constructing intermediate NumPy arrays and
    # performing searchsorted for each spatial bin.
    # ========================================================

    for b, bin_counts in enumerate(bins):

        if not bin_counts:
            continue

        total = 0
        exact = True

        try:

            for tid, count in bin_counts.items():

                X[b, columns[int(tid)]] = count

                if (
                    type(count) is int
                    and count >= 0
                ):

                    total += count

                else:

                    exact = False

        except KeyError as exc:

            raise ValueError(
                "Bin contains taxid absent "
                "from sequence_taxids"
            ) from exc

        # ====================================================
        # Nonnegative integer counts with totals <= 2**24
        # are exactly representable in float32.
        #
        # Preserve the original NumPy reduction behavior
        # for other input types and unusually large totals.
        # ====================================================

        if exact and total <= 2**24:

            totals[b] = total

        else:

            vals = np.fromiter(
                bin_counts.values(),
                dtype=np.float32,
                count=len(bin_counts),
            )

            totals[b] = vals.sum(
                dtype=np.float32
            )

    return EncodedSequenceBins(
        taxids=taxids,
        counts=X,
        totals=totals,
    )


# ============================================================
# All-bin matrix implementation
# ============================================================

def compute_encoded_sequence_features(
    encoded_bins: EncodedSequenceBins,
    feature_context: SequenceFeatureContext,
):

    if encoded_bins.taxids is not feature_context.taxids and not np.array_equal(
        encoded_bins.taxids,
        feature_context.taxids,
    ):
        raise ValueError(
            "Encoded bins and feature context "
            "use different taxid ordering"
        )

    X = encoded_bins.counts
    totals = encoded_bins.totals

    n_bins = X.shape[0]

    n_ranks = len(
        feature_context.canonical_ranks
    )

    result = np.zeros(
        (
            n_bins,
            1 + n_ranks * 3,
        ),
        dtype=np.float32,
    )

    if n_bins == 0:
        return result

    # --------------------------------------------------------
    # The expensive core is now only TWO matrix multiplies
    # for the entire sequence.
    #
    # (bins × taxa) @ (taxa × ranks)
    #          -> (bins × ranks)
    # --------------------------------------------------------

    support = (
        X
        @
        feature_context.support_matrix
    )

    in_lin = (
        X
        @
        feature_context.in_matrix
    )

    desc = (
        support
        -
        in_lin
    )

    out = (
        totals[:, None]
        -
        support
    )

    valid = (
        totals > 0
    )

    denom = np.where(
        valid,
        totals,
        1.0,
    )[:, None]

    result[:, 1::3] = (
        in_lin / denom
    )

    result[:, 2::3] = (
        out / denom
    )

    result[:, 3::3] = (
        desc / denom
    )

    # Leaf feature.
    leaf = feature_context.leaf

    if leaf is not None:

        pos = np.searchsorted(
            encoded_bins.taxids,
            leaf,
        )

        if (
            pos < len(
                encoded_bins.taxids
            )
            and
            encoded_bins.taxids[pos]
            == leaf
        ):
            result[valid, 0] = (
                X[valid, pos]
                /
                totals[valid]
            )

    return result


def iter_candidate_features(
    encoded_bins,
    taxonomy,
    candidates,
    *,
    ancestor_rows=None,
):
    """
    Compute features for multiple candidates simultaneously.

    Parameters
    ----------
    encoded_bins : EncodedSequenceBins
        Spatially encoded k-mer counts for one sequence.

    taxonomy : SequenceTaxonomy
        Precomputed taxonomy information for observed taxids.

    candidates : list
        List of (pred_lineage, pred_at_rank) pairs.

    Yields
    ------
    np.ndarray
        Feature matrix of shape (n_bins, 1 + 3 * n_ranks)
        for each candidate, preserving input order.
    """

    if (
        encoded_bins.taxids is not taxonomy.taxids
        and not np.array_equal(
            encoded_bins.taxids,
            taxonomy.taxids,
        )
    ):
        raise ValueError(
            "Encoded bins and taxonomy use different taxid ordering"
        )

    x = encoded_bins.counts
    totals = encoded_bins.totals

    n_bins, n_taxa = x.shape

    ranks = taxonomy.canonical_ranks

    # ========================================================
    # Estimate temporary memory usage per candidate.
    # Limit block size for long contigs and complex sequences.
    # ========================================================

    size = (
        16 * len(ranks) * (n_taxa + 2 * n_bins + 1)
        + 16 * n_bins
    )

    limit = max(
        1,
        min(
            64,
            (8 * 1024**2) // size,
        ),
    )

    # ========================================================
    # Compute normalization denominators once per sequence.
    # ========================================================

    denom = np.where(
        totals > 0,
        totals,
        1.0,
    )

    # ========================================================
    # Process candidates in bounded blocks.
    # ========================================================

    for start in range(
        0,
        len(candidates),
        limit,
    ):

        block = candidates[
            start:start + limit
        ]

        # ----------------------------------------------------
        # Small candidate sets use the existing implementation.
        # ----------------------------------------------------

        if len(block) <= 2:

            for lineage, mapping in block:

                context = prepare_candidate_context(
                    taxonomy,
                    lineage,
                    mapping,
                )

                yield compute_encoded_sequence_features(
                    encoded_bins,
                    context,
                )

            continue

        # ----------------------------------------------------
        # Construct predicted ancestor arrays for all candidates.
        #
        # Shape: (candidates, 1, ranks)
        # ----------------------------------------------------

        # ====================================================
        # Use precomputed candidate ancestor rows when
        # available. Preserve the existing construction
        # for callers without indexed metadata.
        # ====================================================

        if ancestor_rows is None:

            predicted = np.array(
                [
                    [
                        -1
                        if (
                            value := mapping.get(rank)
                        ) is None
                        else int(value)
                        for rank in ranks
                    ]
                    for _, mapping in block
                ],
                dtype=np.int64,
            )[:, None, :]

        else:

            predicted = ancestor_rows[
                start:start + len(block),
                None,
                :,
            ]

        # ----------------------------------------------------
        # Construct candidate support masks.
        #
        # taxonomy.ancestors: (taxa, ranks)
        # predicted:          (candidates, 1, ranks)
        # support:            (candidates, taxa, ranks)
        # ----------------------------------------------------

        support = (
            (predicted != -1)
            &
            (taxonomy.ancestors == predicted)
        )

        # ----------------------------------------------------
        # Identify exact node matches.
        #
        # Shape: (candidates, taxa, ranks)
        # ----------------------------------------------------

        at_node = (
            taxonomy.taxids[:, None]
            ==
            predicted
        )

        # ----------------------------------------------------
        # Construct candidate membership masks.
        #
        # Shape: (candidates, taxa, ranks)
        # ----------------------------------------------------

        membership = support & (
            at_node | taxonomy.at_rank
        )

        # ----------------------------------------------------
        # Batched matrix multiplication.
        #
        # (bins, taxa)
        #     @
        # (candidates, taxa, ranks)
        #     ->
        # (candidates, bins, ranks)
        # ----------------------------------------------------

        supported = (
            x
            @
            support.astype(np.float32)
        )

        inside = (
            x
            @
            membership.astype(np.float32)
        )

        # ----------------------------------------------------
        # Initialize output features.
        #
        # Shape: (candidates, bins, 22)
        # ----------------------------------------------------

        result = np.zeros(
            (
                len(block),
                n_bins,
                1 + 3 * len(ranks),
            ),
            dtype=np.float32,
        )

        # ----------------------------------------------------
        # Normalize evidence across all candidates and bins.
        #
        # Preserve existing feature ordering:
        #   0       : leaf
        #   1::3    : in lineage
        #   2::3    : out of lineage
        #   3::3    : descendant
        # ----------------------------------------------------

        result[:, :, 1::3] = (
            inside
            /
            denom[:, None]
        )

        result[:, :, 2::3] = (
            (
                totals[:, None]
                -
                supported
            )
            /
            denom[:, None]
        )

        result[:, :, 3::3] = (
            (
                supported
                -
                inside
            )
            /
            denom[:, None]
        )

        # ----------------------------------------------------
        # Vectorized leaf feature computation.
        #
        # Downsampling can remove a candidate's leaf taxid
        # from the retained bins.
        # ----------------------------------------------------

        if n_taxa:

            leaves = np.asarray(
                [
                    int(lineage[-1])
                    for lineage, _ in block
                ],
                dtype=np.int64,
            )

            positions = np.searchsorted(
                taxonomy.taxids,
                leaves,
            ).clip(
                max=n_taxa - 1
            )

            found = (
                taxonomy.taxids[positions]
                ==
                leaves
            )

            np.divide(
                x[:, positions].T,
                denom,
                out=result[:, :, 0],
                where=(
                    found[:, None]
                    &
                    (totals > 0)
                ),
            )

        # ----------------------------------------------------
        # Yield individual candidates in their original order.
        # ----------------------------------------------------

        yield from result


# ============================================================
# Public sequence API
# ============================================================

def compute_sequence_bin_features(
    bins,
    pred_lineage,
    canonical_ranks,
    lineage_at_rank=None,
    taxonomy_lookup=None,
    sequence_taxids=None,
    encoded_bins=None,
    return_numpy=True,
):

    if taxonomy_lookup is None:
        taxonomy_lookup = (
            get_worker_taxonomy_lookup(
                canonical_ranks
            )
        )

    if encoded_bins is None:

        encoded_bins = (
            encode_sequence_bins(
                bins,
                sequence_taxids,
            )
        )

    context = (
        prepare_sequence_feature_context(
            sequence_taxids=(
                encoded_bins.taxids
            ),
            pred_lineage=pred_lineage,
            canonical_ranks=canonical_ranks,
            lineage_at_rank=lineage_at_rank,
            taxonomy_lookup=taxonomy_lookup,
        )
    )

    result = (
        compute_encoded_sequence_features(
            encoded_bins,
            context,
        )
    )

    if return_numpy:
        return result

    return result.tolist()


# ============================================================
# Backward-compatible single-bin API
# ============================================================

def compute_bin_features(
    kmer_tax_counts,
    pred_lineage,
    canonical_ranks,
    lineage_at_rank=None,
    feature_context=None,
    taxonomy_lookup=None,
    return_numpy=False,
):

    if taxonomy_lookup is None:
        taxonomy_lookup = (
            get_worker_taxonomy_lookup(
                canonical_ranks
            )
        )

    if feature_context is None:

        feature_context = (
            prepare_sequence_feature_context(
                sequence_taxids=(
                    kmer_tax_counts.keys()
                ),
                pred_lineage=pred_lineage,
                canonical_ranks=canonical_ranks,
                lineage_at_rank=lineage_at_rank,
                taxonomy_lookup=taxonomy_lookup,
            )
        )

    encoded = encode_sequence_bins(
        [kmer_tax_counts],
        sequence_taxids=(
            feature_context.taxids
        ),
    )

    vec = (
        compute_encoded_sequence_features(
            encoded,
            feature_context,
        )[0]
    )

    if return_numpy:
        return vec

    return vec.tolist()


# ============================================================
# Cache reset
# ============================================================

def clear_feature_caches():

    global _WORKER_TAXONOMY_LOOKUP
    global _WORKER_TAXONOMY_LOOKUP_KEY

    _WORKER_TAXONOMY_LOOKUP = None
    _WORKER_TAXONOMY_LOOKUP_KEY = None

    _cached_rank_helpers.cache_clear()
    _cached_taxid_metadata.cache_clear()
    _resample_plan.cache_clear()