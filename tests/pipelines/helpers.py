"""Deterministic extraction and filtering against the frozen test taxonomy."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import torch

DATA = Path(__file__).resolve().parents[1] / "test_data"


def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, (
        f"command failed\nCMD: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    return res


def single_shard(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    outputs = manifest["outputs"]
    assert len(outputs) == 1, outputs
    name = outputs[0]
    assert Path(name).name == name, name
    assert sorted(p.name for p in folder.glob("*.pt")) == [name], folder
    return folder / name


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


def assert_filtered(filtered, workers=None):
    def ordered(path):
        frame = pd.read_csv(path, sep="\t")
        return frame.sort_values(list(frame.columns)).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        ordered(filtered), ordered(DATA / "filtered.txt"),
        check_dtype=False, check_exact=False,
        atol=1e-3 if workers == 1 else 1e-5,
        rtol=1e-6 if workers == 1 else 1e-4,
    )


def command(output, db, backend, workers=1):
    return [sys.executable, "-m", "perseus.cli", "extract",
            "--threads", str(workers), "--backend", backend,
            str(DATA / "test_kraken.txt"), str(output), str(db)]


# Intercept the actual compiled entry point in the CLI subprocess. Each
# wrapper delegates to the real function and records successful returns.
PROBE = """
import runpy, sys
from perseus.features.backends import native_backend, cuda_backend

def observe(fn, name):
    def call(*args):
        result = fn(*args)
        if name == 'native' or result == 0:
            print('PERSEUS_EXECUTED ' + name, file=sys.stderr, flush=True)
        return result
    return call

original = cuda_backend.CudaEvaluator.__init__
def init(self, *args, **kwargs):
    original(self, *args, **kwargs)
    self.launch = observe(self.launch, "cuda")
cuda_backend.CudaEvaluator.__init__ = init
kernel = native_backend._kernel
native_backend._kernel = lambda: observe(kernel(), "native")
runpy.run_module("perseus.cli", run_name="__main__")
"""


def extract(output, db, backend, *, batch=None, pairs=None, probe=False, prefix=(), policy=None):
    args = command(output, db, backend)
    if probe:
        args[1:3] = ["-c", PROBE]
    if backend != "cpu":
        args.append("--batch-diagnostics")
    if policy is not None:
        args.extend(["--batch-policy", policy])
    if batch is not None:
        args.extend(["--packed-batch-size", str(batch)])
    if pairs is not None:
        args.extend(["--packed-pair-limit", str(pairs)])
    res = run_cmd([*prefix, *args])
    shard = single_shard(output)
    config = json.loads((output / "manifest.json").read_text())["extraction"]
    assert config["backend"] == backend and config["workers"] == 1, config
    reports = []
    if backend != "cpu":
        default = (1024, 1048576) if backend == "cuda" else (128, 131072)
        assert config["batch"] == (batch or default[0])
        assert config["pair_limit"] == (pairs or default[1])
        if backend == "cuda":
            assert config["policy"] == "expanded"
        logs = res.stdout + "\n" + res.stderr
        decoder = json.JSONDecoder()
        for part in logs.split("PERSEUS_BATCH ")[1:]:
            reports.append(decoder.raw_decode(part)[0])
        batches = sum(r.get("batches", 0) for r in reports)
        assert batches > 0, logs
        assert sum(r.get("packed_candidates", 0) for r in reports) > 0
        if backend == "cuda":
            data = torch.load(shard, map_location="cpu", weights_only=True)
            assert sum(r.get("packed_candidates", 0) for r in reports) == len(data["seq_id"])
            assert not any(r.get("fallback_candidates", 0) for r in reports)
        if probe:
            assert logs.count("PERSEUS_EXECUTED " + backend) == batches, logs
    return shard, reports
