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

from .encoding import encode_sequence_bins, EncodedSequenceBins, _to_unique_taxids
from .taxonomy import TaxonomyLookup as TaxonomyLookup,SequenceTaxonomy as SequenceTaxonomy,candidate_metadata as candidate_metadata,prepare_sequence_taxonomy as prepare_sequence_taxonomy,build_taxonomy_lookup as build_taxonomy_lookup,get_worker_taxonomy_lookup as get_worker_taxonomy_lookup,_find_taxid_indices as _find_taxid_indices,_get_taxonomy_arrays as _get_taxonomy_arrays,_cached_taxid_metadata as _cached_taxid_metadata,_cached_rank_helpers as _cached_rank_helpers, clear_feature_caches as _clear_lookup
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
    _clear_lookup()
    _resample_plan.cache_clear()
