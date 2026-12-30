#!/usr/bin/env python3

import os

# Must happen before NumPy/Pandas load BLAS.
os.environ.setdefault(
    "OMP_NUM_THREADS",
    "1",
)
os.environ.setdefault(
    "OPENBLAS_NUM_THREADS",
    "1",
)
os.environ.setdefault(
    "MKL_NUM_THREADS",
    "1",
)
os.environ.setdefault(
    "NUMEXPR_NUM_THREADS",
    "1",
)

import argparse as ap
import json
import logging
import multiprocessing as mp
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from alive_progress import alive_bar

import perseus.utils.globals as globals_mod
from perseus.features.config import resolve_config
from perseus.features.init import (
    close_database,
    effective_nprocs,
    init_feature_worker,
    init_worker,
    reset_taxonomy_caches,
)
from perseus.features.parsing import TOKEN_RE
from perseus.features.processing import (
    process_chunk_and_write,
    process_chunk_and_write_wrapper,
)
from perseus.features.tax_precompute import (
    fetch_feature_maps_batch,
    init_taxonomy_map_worker,
)
from perseus.utils.constants import (
    CANONICAL_RANKS,
    N_CHANNELS,
)
from perseus.utils.tax_utils import (
    get_ncbi,
    normalize_taxid,
)

LOG = logging.getLogger(__name__)


def collect_unique_taxids(
    file_path,
    *,
    raw=False,
    row_ids=None,
):
    """
    Collect distinct taxids from Kraken2 k-mer assignments.

    Parameters
    ----------
    file_path : str or Path
        Kraken2 output file.

    raw : bool
        Return raw taxids without individual normalization.

    row_ids : set or None
        Optionally collect numeric sequence-level Kraken2
        assignments for bulk normalization.

    Returns
    -------
    set
        Unique k-mer taxids.
    """

    ids = set()

    with open(
        file_path,
        encoding="utf-8",
        errors="replace",
    ) as fh:
        for line in fh:
            parts = line.split(
                "\t",
                4,
            )

            if len(parts) < 5:
                continue

            # Collect sequence-level taxonomy assignments.

            if row_ids is not None and parts[0] == "C":
                try:
                    row_ids.add(int(parts[2]))

                except ValueError:
                    pass

            # Collect raw k-mer taxids.
            #
            # Defer normalization until all unique taxids
            # have been identified.

            for match in TOKEN_RE.finditer(parts[4]):
                try:
                    ids.add(int(match[1]))

                except ValueError:
                    continue

    # Optimized extraction path.

    if raw:
        return ids

    # Preserve normalized output for existing callers.

    return {t for tid in ids if (t := normalize_taxid(tid)) is not None}


def build_normalization_map(
    ids,
    ncbi,
):
    """
    Normalize taxids using bulk lineage retrieval.

    Live taxids are resolved in batches. Missing and merged
    taxids fall back to ETE3's scalar lineage lookup.

    Returns
    -------
    dict[int, int]
        Raw taxid to normalized taxid mapping.
    """

    result = {}

    source = iter(ids)

    bulk = getattr(
        ncbi,
        "get_lineage_translator",
        None,
    )

    # Process unique taxids in bounded batches.

    for batch in iter(
        lambda: list(
            islice(
                source,
                512,
            )
        ),
        [],
    ):
        paths = bulk(batch) if callable(bulk) else {}

        for tid in batch:
            path = paths.get(tid)

            # Bulk ETE3 queries can omit merged taxids.
            #
            # Use scalar retrieval for those cases to preserve
            # ETE3's existing merged-taxid resolution.

            if not path and tid:
                try:
                    path = ncbi.get_lineage(tid)

                except ValueError:
                    path = None

            # Keep unresolved taxids unchanged.
            # Preserve taxid zero.

            result[tid] = int(path[-1]) if path and tid else tid

    return result


def read_kraken_file(
    file_path,
    output_path,
    db_path,
    rows_per_chunk=5000,
    threads=0,
    max_bins_per_seq=None,
    shard_size=4096,
    target_length=1024,
    to_dtype="float32",
    min_tax_kmers=10,
    *,
    config=None,
):
    config = config or resolve_config()
    workers = config.workers(threads, effective_nprocs)
    reset_taxonomy_caches()
    previous = {
        k: v
        for k, v in vars(globals_mod).items()
        if k.startswith("_shared_") or k in ("NCBI", "_ete3_tmpdir")
    }
    globals_mod.NCBI = None
    with TemporaryDirectory(prefix="perseus_extract_") as root:
        try:
            return _extract(
                file_path,
                output_path,
                db_path,
                rows_per_chunk,
                workers,
                max_bins_per_seq,
                shard_size,
                target_length,
                to_dtype,
                min_tax_kmers,
                config,
                root,
            )
        finally:
            close_database()
            for k in tuple(vars(globals_mod)):
                if (k.startswith("_shared_") or k == "_ete3_tmpdir") and k not in previous:
                    delattr(globals_mod, k)
            vars(globals_mod).update(previous)
            reset_taxonomy_caches()


def _extract(
    file_path,
    output_path,
    db_path,
    rows_per_chunk,
    nprocs,
    max_bins_per_seq,
    shard_size,
    target_length,
    to_dtype,
    min_tax_kmers,
    config,
    root,
):
    LOG.info("Extraction backend=%s workers=%d", config.backend, nprocs)

    LOG.info("Starting feature extraction...")

    mess_true_file = None
    mess_input_file = None
    topk_taxa = None
    neg_extra = None
    is_training = False

    row_ids = set()

    raw_ids = collect_unique_taxids(
        file_path,
        raw=True,
        row_ids=row_ids,
    )

    # Initialize the taxonomy database before normalization.

    globals_mod.NCBI = get_ncbi(db_path)

    # Normalize all distinct taxids in bulk.

    normalization = build_normalization_map(
        raw_ids | row_ids,
        globals_mod.NCBI,
    )

    # Preserve the original precomputation taxid set.
    #
    # Sequence-level IDs are included in normalization,
    # but only k-mer taxids determine feature precomputation.

    all_taxids = {normalization[tid] for tid in raw_ids}

    if nprocs > 1:
        close_database()
    del raw_ids, row_ids

    if not all_taxids:
        raise RuntimeError("No valid taxonomic evidence was found")

    LOG.info(
        "Found %d unique taxids",
        len(all_taxids),
    )

    # Precompute only taxonomy information actually used

    lineage_map = {}
    canonical_map = {}
    rank_idx_map = {}

    # Kept only for compatibility with existing init_worker.
    descendant_map = {}

    # Group taxids into batches for bulk database retrieval.
    #
    # all_taxids is a set, so consume it using an iterator
    # instead of constructing a second full collection.

    source = iter(all_taxids)

    batches = iter(
        lambda: list(
            islice(
                source,
                512,
            )
        ),
        [],
    )

    # Store records returned from single-process or
    # multiprocessing taxonomy retrieval.

    def store_records(
        results,
        bar=None,
    ):

        for (
            tid,
            lineage,
            canonicals,
            rank_idx,
        ) in chain.from_iterable(results):
            lineage_map[tid] = lineage

            canonical_map[tid] = canonicals

            rank_idx_map[tid] = rank_idx

            if bar is not None:
                bar()

    # Single-process taxonomy precomputation.

    if nprocs <= 1:
        store_records(
            map(
                fetch_feature_maps_batch,
                batches,
            )
        )

    # Multiprocessing taxonomy precomputation.

    else:
        with mp.Pool(
            processes=nprocs,
            initializer=init_taxonomy_map_worker,
            initargs=(db_path, root),
        ) as pool:
            results = pool.imap_unordered(
                fetch_feature_maps_batch,
                batches,
                chunksize=1,
            )

            with alive_bar(
                len(all_taxids),
                title="Precomputing taxonomy",
            ) as bar:
                store_records(
                    results,
                    bar,
                )

    # Validate taxonomy compatibility

    close_database()
    missing_taxids = [tid for tid in all_taxids if tid > 0 and not lineage_map.get(tid)]

    if missing_taxids:
        raise ValueError(
            f"{len(missing_taxids)} Kraken2 tax IDs are missing "
            "from the supplied ETE3 taxonomy database. "
            f"Examples: {missing_taxids[:10]}. "
            "Check that Perseus uses the taxonomy generated "
            "from the same Kraken2 database as the input."
        )

    LOG.info("Taxonomy precomputation complete")

    # Output

    out_dir = Path(output_path)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Share the normalization lookup with extraction workers.

    tax_context = {
        "normalization": normalization,
        "scratch_root": root,
        "config": config,
    }

    from contextlib import nullcontext

    with mp.Manager() if nprocs > 1 else nullcontext() as manager:
        manifest_paths = manager.list() if manager else []
        with pd.read_csv(
            file_path,
            sep="\t",
            header=None,
            names=[
                "Classified",
                "ID",
                "Taxonomy",
                "Length",
                "Kmers",
            ],
            dtype={
                "Classified": "category",
                "ID": "string",
                "Taxonomy": "string",
                "Length": "int32",
                "Kmers": "string",
            },
            engine="c",
            chunksize=rows_per_chunk,
        ) as reader:
            if nprocs <= 1:
                init_worker(
                    tax_context,
                    lineage_map,
                    descendant_map,
                    canonical_map,
                    str(out_dir),
                    db_path,
                    shard_size,
                    target_length,
                    to_dtype,
                    manifest_paths,
                )

                globals_mod._shared_rank_idx_map = rank_idx_map

                with alive_bar(
                    title="Processing chunks",
                    unknown="dots_waves",
                ) as bar:
                    for chunk in reader:
                        process_chunk_and_write(
                            chunk,
                            max_bins_per_seq=(max_bins_per_seq),
                            mess_true_file=(mess_true_file),
                            mess_input_file=(mess_input_file),
                            topk_taxa=topk_taxa,
                            min_tax_kmers=(min_tax_kmers),
                            neg_extra=neg_extra,
                            is_training=(is_training),
                        )

                        bar()

            else:
                with mp.Pool(
                    processes=nprocs,
                    initializer=init_feature_worker,
                    initargs=(
                        tax_context,
                        lineage_map,
                        descendant_map,
                        canonical_map,
                        rank_idx_map,
                        str(out_dir),
                        db_path,
                        shard_size,
                        target_length,
                        to_dtype,
                        manifest_paths,
                    ),
                ) as pool:
                    results = pool.imap_unordered(
                        process_chunk_and_write_wrapper,
                        (
                            (
                                chunk,
                                max_bins_per_seq,
                                mess_true_file,
                                mess_input_file,
                                topk_taxa,
                                min_tax_kmers,
                                neg_extra,
                                is_training,
                            )
                            for chunk in reader
                        ),
                        chunksize=1,
                    )

                    with alive_bar(
                        title=("Processing chunks"),
                        unknown="dots_waves",
                    ) as bar:
                        for _ in results:
                            # No gc.collect() after every chunk.
                            bar()

        # Manifest

        mani = {
            "source": str(file_path),
            "outputs": list(manifest_paths),
            "channels": N_CHANNELS,
            "target_length": int(target_length),
            "dtype": str(to_dtype),
            "shard_size": shard_size,
            "topk_taxa": topk_taxa,
            "min_tax_kmers": (min_tax_kmers),
            "neg_extra": neg_extra,
            "labels": {
                "labels_per_rank": (f"length {len(CANONICAL_RANKS)}; equality per canonical rank"),
                "rank_index": (f"index in CANONICAL_RANKS: {CANONICAL_RANKS}"),
            },
        }

        mani["extraction"] = {
            "backend": config.backend,
            "policy": config.policy,
            "workers": nprocs,
            "batch": config.batch_size,
            "pair_limit": config.pair_limit,
        }
        mani_path = out_dir / "manifest.json"

        with open(
            mani_path,
            "w",
        ) as fh:
            json.dump(
                mani,
                fh,
                indent=2,
            )

        LOG.info(
            "Wrote shard manifest -> %s",
            mani_path,
        )


def main():
    from perseus.features.arguments import add_extract_arguments

    parser = ap.ArgumentParser()
    add_extract_arguments(parser)
    run_extract(parser.parse_args())


def run_extract(args):
    config = resolve_config(
        args.backend,
        args.packed_batch_size,
        args.packed_pair_limit,
        args.batch_policy,
        args.batch_diagnostics,
    )
    if args.shard_size < 1 or args.rows_per_chunk < 1:
        raise ValueError("Shard and chunk sizes must be positive")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not (Path(args.db_dir) / "taxa.sqlite").is_file():
        LOG.error("ETE3 taxonomy database not found at %s", Path(args.db_dir) / "taxa.sqlite")
        LOG.error("Run `perseus setup %s` first", args.db_dir)
        raise SystemExit(1)

    # Run extraction
    read_kraken_file(
        args.file_path,
        args.output_path,
        args.db_dir,
        rows_per_chunk=args.rows_per_chunk,
        threads=args.threads,
        max_bins_per_seq=args.max_bins_per_seq,
        shard_size=args.shard_size,
        target_length=args.target_length,
        to_dtype=args.to_dtype,
        min_tax_kmers=args.min_tax_kmers,
        config=config,
    )



if __name__ == "__main__":
    main()
