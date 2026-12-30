"""Deterministic extraction and filtering against the frozen test taxonomy."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import torch

DATA = Path(__file__).resolve().parents[1] / "test_data"


def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, (
        f"command failed\nCMD: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )


def single_shard(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    outputs = manifest["outputs"]
    assert len(outputs) == 1, outputs
    name = outputs[0]
    assert Path(name).name == name, name
    assert sorted(p.name for p in folder.glob("*.pt")) == [name], folder
    return folder / name


def test_reference_manifest():
    assert single_shard(DATA / "test_shards").is_file()


def assert_shard_matches(observed_path, expected_path):
    observed = torch.load(observed_path, map_location="cpu", weights_only=True)
    expected = torch.load(expected_path, map_location="cpu", weights_only=True)
    assert observed.keys() == expected.keys(), "Shard keys differ"
    for key, reference in expected.items():
        actual = observed[key]
        if isinstance(reference, torch.Tensor):
            torch.testing.assert_close(
                actual, reference, rtol=0, atol=0, equal_nan=True,
                msg=lambda msg: f"Tensor mismatch for {key}: {msg}",
            )
        else:
            assert type(actual) is type(reference), f"Type mismatch for {key}"
            assert actual == reference, f"Metadata mismatch for {key}"


def check_pipeline(tmp_path, db_dir, workers=None):
    kraken = DATA / "test_kraken.txt"
    output = tmp_path / "extracted_output"
    filtered = tmp_path / "filtered_output.txt"
    cli = [sys.executable, "-m", "perseus.cli"]
    options = [] if workers is None else ["--threads", str(workers)]
    run_cmd([*cli, "extract", *options, str(kraken), str(output), str(db_dir)])
    assert_shard_matches(single_shard(output), single_shard(DATA / "test_shards"))
    run_cmd([*cli, "filter", str(output), str(kraken), str(filtered), str(db_dir)])

    def ordered(path):
        frame = pd.read_csv(path, sep="\t")
        return frame.sort_values(list(frame.columns)).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        ordered(filtered), ordered(DATA / "filtered.txt"),
        check_dtype=False, check_exact=False,
        atol=1e-3 if workers == 1 else 1e-5,
        rtol=1e-6 if workers == 1 else 1e-4,
    )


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
