import os
import shutil
import tempfile
import logging
from ete3 import NCBITaxa

import perseus.utils.globals as globals_mod
from perseus.utils.tax_utils import get_ncbi

def effective_nprocs():
    """
    Determine the effective number of CPU cores available to this process

    Returns:
        int: Number of CPU cores
    """
    if 'SLURM_CPUS_PER_TASK' in os.environ:
        try:
            return max(1, int(os.environ['SLURM_CPUS_PER_TASK']))
        except Exception:
            pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


def reset_taxonomy_caches():
    from .features import clear_feature_caches
    from .processing import _cached_true_rank_tuple
    from perseus.utils import tax_utils as tax
    clear_feature_caches()
    _cached_true_rank_tuple.cache_clear()
    for fn in (tax.normalize_taxid, tax.get_taxid_rank_raw, tax.get_lineage_path,
               tax.cached_get_rank, tax.get_taxid_to_rank, tax.get_descendants):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()

def close_database():
    conn = getattr(globals_mod.NCBI, "db", None)
    if conn is not None:
        conn.close()
    globals_mod.NCBI = None

def cleanup_ete3_tmpdir():
    tmpdir = getattr(globals_mod, "_ete3_tmpdir", None)
    if tmpdir:
        close_database()
        shutil.rmtree(tmpdir, ignore_errors=True)
        globals_mod._ete3_tmpdir = None

def _init_ncbi_private_db(db_path: str, root=None):
    """Load a private ETE3 SQLite copy for this worker."""
    source = os.path.join(db_path, "taxa.sqlite")

    if not os.path.isfile(source):
        raise FileNotFoundError(source)

    tmpdir = tempfile.mkdtemp(dir=root, prefix="perseus_ete3db_")
    destination = os.path.join(tmpdir, "taxa.sqlite")

    try:
        shutil.copy2(source, destination)
        taxonomy = get_ncbi(tmpdir)
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    reset_taxonomy_caches()
    globals_mod._ete3_tmpdir = tmpdir
    globals_mod.NCBI = taxonomy


def init_feature_worker(
    tax_context,
    lineage_map,
    descendant_map,
    canonical_map,
    rank_idx_map,
    out_dir,
    db_path,
    shard_size,
    target_length,
    to_dtype,
    manifest_paths,
):
    """
    Initialize a feature extraction worker.
    """

    init_worker(
        tax_context,
        lineage_map,
        descendant_map,
        canonical_map,
        out_dir,
        db_path,
        shard_size,
        target_length,
        to_dtype,
        manifest_paths,
    )

    import perseus.utils.globals as globals

    globals._shared_rank_idx_map = (
        rank_idx_map
    )

def init_worker(
    tc, 
    lineage_map, 
    descendant_map, 
    canonical_map, 
    out_dir,
    db_path,
    shard_size=4096, 
    target_length=1024,
    to_dtype="float32",
    manifest_paths=None, 
    mess_true_file=None, 
    mess_input_file=None,
):
    """
    Init for the feature-extraction pool: set globals + private NCBI DB copy
    """
    globals_mod._shared_tax_context    = tc
    globals_mod._shared_rank_idx_map = None
    globals_mod._shared_lineage_map    = lineage_map
    globals_mod._shared_descendant_map = descendant_map
    globals_mod._shared_canonical_map  = canonical_map
    globals_mod._shared_out_dir        = out_dir

    globals_mod._shared_shard_size     = int(shard_size)
    globals_mod._shared_target_length  = int(target_length)
    globals_mod._shared_to_dtype       = str(to_dtype)
    globals_mod._shared_manifest_paths = manifest_paths  # Manager.list shared across workers
    globals_mod._shared_mess_true_file = mess_true_file
    globals_mod._shared_mess_input_file = mess_input_file

    _init_ncbi_private_db(db_path, (tc or {}).get("scratch_root"))


def _next_worker_part_name(ext="parquet"):
    """
    Generate a unique part/shard name for this worker
    """
    globals_mod._worker_part_idx += 1
    return f"part-p{os.getpid()}-{globals_mod._worker_part_idx:06d}.{ext}"