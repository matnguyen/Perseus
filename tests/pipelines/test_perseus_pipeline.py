import os
import sys

import pytest

from .helpers import DATA, assert_filtered, assert_shard_matches, run_cmd, single_shard


def test_reference_manifest():
    assert single_shard(DATA / "test_shards").is_file()


def check_pipeline(tmp_path, db_dir, workers=None):
    kraken = DATA / "test_kraken.txt"
    output = tmp_path / "extracted_output"
    filtered = tmp_path / "filtered_output.txt"
    cli = [sys.executable, "-m", "perseus.cli"]
    options = [] if workers is None else ["--threads", str(workers)]
    run_cmd([*cli, "extract", *options, str(kraken), str(output), str(db_dir)])
    assert_shard_matches(single_shard(output), single_shard(DATA / "test_shards"))
    run_cmd([*cli, "filter", str(output), str(kraken), str(filtered), str(db_dir)])

    assert_filtered(filtered, workers)


@pytest.mark.pipeline
def test_extract_then_filter_end_to_end_auto(tmp_path, taxonomy_db):
    check_pipeline(tmp_path, taxonomy_db)


@pytest.mark.pipeline
def test_extract_then_filter_end_to_end_multithreaded(tmp_path, taxonomy_db):
    check_pipeline(tmp_path, taxonomy_db, 4)


@pytest.mark.pipeline
def test_extract_then_filter_end_to_end_single_threaded(tmp_path, taxonomy_db):
    check_pipeline(tmp_path, taxonomy_db, 1)


@pytest.mark.pipeline
@pytest.mark.skipif(os.getenv("PERSEUS_TEST_LIVE_SETUP") != "1", reason="Live NCBI opt-in")
def test_live_ncbi_setup(tmp_path):
    db = tmp_path / "db"
    run_cmd([sys.executable, "-m", "perseus.cli", "setup", str(db)])
    assert (db / "taxa.sqlite").stat().st_size > 0
