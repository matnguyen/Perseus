# Accelerated extraction and pre-merge checks

Keep the normal CPU path available on machines without a compiler or GPU. Build extensions once per environment on Linux. Run from the full checkout.

```bash
python -m pip install -e '.[dev]'
perseus extract --help
python -m pytest -m 'not pipeline'
python -m pytest -m pipeline
perseus build --backend native
PERSEUS_TEST_NATIVE=1 python -m pytest tests/features
```

The native build needs g++ with C++17. The CUDA build uses nvcc targeting sm_80 for the A100. Use a GPU allocation with CUDA-enabled PyTorch. Override the executable with CXX or NVCC. The cache lives under XDG_CACHE_HOME or ~/.cache in perseus/extensions. Rebuild on compiler or CUDA changes. Remove stale checkout-local libraries before testing a clean installation.

```bash
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
perseus build --backend cuda
PERSEUS_TEST_NATIVE=1 PERSEUS_TEST_CUDA=1 python -m pytest tests/features -rs
DB="$HOME/prj/db/perseus_db/ncbi_11_20_2026"
out=$(mktemp -d)
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/extract" \
  perseus extract --backend cuda --threads 1 --batch-diagnostics \
  benchmark_100k.tsv "$out/shards" "$DB"
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "$out/extract.nsys-rep"
```

Check for the perseus_packed_rows kernel. A successful run with memory transfers alone cannot confirm GPU execution. Inspect the manifest and counters. For the original V11c input and settings, D had 137 launches, 1,571,231 packed candidates and zero splits. Counts depend on data and chunk boundaries.

| Backend | Default policy | Records | Pair limit |
|---|---|---:|---:|
| cpu | unpacked | — | — |
| numpy | legacy | 128 | 131072 |
| native | legacy | 128 | 131072 |
| cuda | expanded | 1024 | 1048576 |

CUDA takes one worker, including automatic mode. For packed modes use --packed-batch-size, --packed-pair-limit and --batch-policy. The audit policy collects diagnostics and uses the conservative lookup. Expanded batching extends the lookup and can split larger sequences. Explicit CLI fields override their respective PERSEUS_PACKED_BACKEND, PERSEUS_PACKED_BATCH, PERSEUS_PACKED_PAIRS and PERSEUS_BATCH_POLICY values. A zero batch disables packing, even with an explicit accelerated backend. Unset old overrides for reproducible runs. Batch sizes here are independent of filter inference.

## Release comparison

Use a separate clean reference worktree, enough local temporary disk for one extraction at a time, and the same database and inputs for all trials.

```bash
git fetch origin main
git worktree add --detach ../Perseus-reference origin/main
python benchmarks/validate_release.py --reference-src ../Perseus-reference/src \
  --input benchmark_100k.tsv --db "$DB" --workers 2 --repeats 5 --cuda
```

Omit --cuda on CPU machines. The script times extraction in fresh processes, rotates order and removes each temporary output after checking it. It uses the main Python API to avoid the old CLI's global cleanup. Single-worker output must have matching ordered records. The multiworker native run compares a multiset with duplicates preserved. Checks cover candidate identity, valid feature bytes, lengths, label values and dtypes, rank indices and true taxon. Padding and filenames are ignored. This check assumes default variable-length extraction. Also run the project's pipeline tests and compare downstream filter decisions with the same model and device. Include a second dataset with different read lengths and test merged taxids, training labels and nondefault resampling separately.

## Merge checklist

- Inspect git diff --check and the pull request diff against main. Exclude profiles, databases, generated shards and shared objects.
- Build from a clean checkout with python -m build. Run python -m twine check dist/* and inspect the wheel for models and both kernel sources. Test a fresh install outside the checkout.
- Require the CPU matrix, installed native job, pipeline tests and an A100 run. Record the commit, reference revision, environment, candidate counts, medians and peak memory. Investigate any mismatch before merging.
- Open a pull request against main with those results. Keep V12 on a subsequent branch. If releasing as 1.3.0, update project.version in pyproject.toml in a separate release commit and verify the CLI and package metadata agree before tagging.
