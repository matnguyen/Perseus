#!/usr/bin/env bash
# Run inside a GPU allocation with the Perseus environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PERSEUS_TEST_CUDA=1
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA allocation and CUDA-enabled PyTorch required")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
python -m perseus.cli build --backend cuda
if [[ "${PERSEUS_TEST_NSYS:-0}" == 1 ]]; then
    "${NSYS:-nsys}" --version
    selection="cuda"
else
    selection="cuda and not nsys"
fi
python -m pytest --strict-markers tests/features tests/pipelines -m "$selection" -v -rs "$@"
