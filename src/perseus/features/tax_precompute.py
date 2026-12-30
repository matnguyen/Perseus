import perseus.utils.globals as globals

from perseus.utils.constants import CANONICAL_RANKS
from perseus.utils.tax_utils import (
    canonicalize_rank,
    get_canonical_taxid_for_rank,
)

from perseus.features.init import (
    _init_ncbi_private_db,
)


def init_taxonomy_map_worker(
    db_path, root=None,
):
    """
    Initialize a private ETE/NCBI database for a multiprocessing worker.
    """
    _init_ncbi_private_db(
        db_path, root
    )


def fetch_feature_maps(
    tid,
):
    """
    Precompute only taxonomy metadata required by Perseus
    feature extraction.

    Returns
    -------
    tuple
        (
            taxid,
            lineage,
            canonical_map,
            rank_idx,
        )
    """
    tid = int(tid)

    ncbi = globals.NCBI

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    try:
        lineage = tuple(
            ncbi.get_lineage(
                tid
            )
        )

    except Exception:
        lineage = ()

    # --------------------------------------------------------
    # Canonical ancestor mapping
    # --------------------------------------------------------

    try:
        canonicals = (
            get_canonical_taxid_for_rank(
                tid,
                CANONICAL_RANKS,
                ncbi,
            )
        )

    except Exception:

        canonicals = {
            rank: None
            for rank in CANONICAL_RANKS
        }

    # --------------------------------------------------------
    # Taxid's own canonical rank
    # --------------------------------------------------------

    try:

        raw_rank = (
            ncbi.get_rank(
                [tid]
            ).get(
                tid
            )
        )

        canonical_rank = (
            canonicalize_rank(
                raw_rank
            )
        )

        try:
            rank_idx = (
                CANONICAL_RANKS.index(
                    canonical_rank
                )
            )

        except ValueError:
            rank_idx = -1

    except Exception:
        rank_idx = -1

    return (
        tid,
        lineage,
        canonicals,
        rank_idx,
    )


def fetch_feature_maps_batch(
    taxids,
):
    """
    Retrieve taxonomy information for multiple taxids at once.

    Returns a list of tuples containing:
        (
            taxid,
            lineage,
            canonical_map,
            rank_idx,
        )

    Preserves the output structure and canonical rank
    selection behavior of fetch_feature_maps().
    """

    ids = [
        int(t)
        for t in taxids
    ]

    if not ids:
        return []

    ncbi = globals.NCBI

    # ========================================================
    # Fall back to scalar retrieval if bulk lineage lookup
    # is unavailable.
    # ========================================================

    bulk = getattr(
        ncbi,
        "get_lineage_translator",
        None,
    )

    if not callable(bulk):

        return [
            fetch_feature_maps(t)
            for t in ids
        ]

    try:

        # ====================================================
        # Retrieve all requested lineages in one query.
        # ====================================================

        tracks = bulk(ids)

        # ====================================================
        # Collect unique ancestors across all lineages.
        # ====================================================

        nodes = sorted(
            {
                node
                for path in tracks.values()
                for node in path
            }
        )

        # ====================================================
        # Retrieve raw ranks in bounded batches.
        # ====================================================

        ranks = {}

        for start in range(
            0,
            len(nodes),
            512,
        ):

            ranks.update(
                ncbi.get_rank(
                    nodes[start:start + 512]
                )
            )

    except (
        ValueError,
        TypeError,
        NotImplementedError,
    ):

        return [
            fetch_feature_maps(t)
            for t in ids
        ]

    # ========================================================
    # Canonicalize each distinct ancestor rank once.
    # ========================================================

    canonical = {
        t: canonicalize_rank(rank)
        for t, rank in ranks.items()
    }

    # ========================================================
    # Map canonical ranks to feature indices.
    # ========================================================

    indices = {
        rank: i
        for i, rank in enumerate(
            CANONICAL_RANKS
        )
    }

    records = []

    # ========================================================
    # Construct per-taxid metadata entirely in memory.
    # ========================================================

    for tid in ids:

        path = tracks.get(tid)

        # ----------------------------------------------------
        # ETE3's bulk lineage lookup does not resolve merged
        # taxids in the same way as get_lineage().
        #
        # Preserve existing behavior for these cases.
        # ----------------------------------------------------

        if (
            not tid
            or not path
            or path[-1] != tid
        ):

            records.append(
                fetch_feature_maps(tid)
            )

            continue

        # ----------------------------------------------------
        # Construct canonical ancestor mapping.
        #
        # Preserve the first matching ancestor encountered
        # when traversing from root to leaf.
        # ----------------------------------------------------

        ancestors = dict.fromkeys(
            CANONICAL_RANKS
        )

        for node in path:

            rank = canonical.get(node)

            if (
                rank in ancestors
                and ancestors[rank] is None
            ):

                ancestors[rank] = node

        # ----------------------------------------------------
        # Determine the taxid's own canonical rank.
        # ----------------------------------------------------

        rank_idx = indices.get(
            canonical.get(tid),
            -1,
        )

        records.append(
            (
                tid,
                tuple(path),
                ancestors,
                rank_idx,
            )
        )

    return records