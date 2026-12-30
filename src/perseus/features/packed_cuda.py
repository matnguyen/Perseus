"""V9 CUDA backend. Import only when explicitly selected."""
import ctypes
from pathlib import Path

import numpy as np


def _inputs(b, n_taxa):
    n, m = len(b.seq_bins) - 1, len(b.candidates)
    if n <= 0 or b.truth.shape != (n, 7) or b.leaves.shape != (m,) or (
        b.counts.shape != b.observed.shape or b.seq_candidates.shape != (n+1,)
    ):
        raise ValueError("Inconsistent packed batch shapes")
    for a, end in ((b.seq_bins, len(b.bin_ptr)-1), (b.seq_candidates, m),
                   (b.bin_ptr, len(b.observed))):
        if (a.ndim != 1 or a.dtype != np.int64 or not a.size or a[0] != 0
                or a[-1] != end or np.any(a[1:] <= a[:-1])):
            raise ValueError("Invalid packed offsets")
    for a in (b.observed, b.candidates):
        if a.ndim != 1 or a.dtype != np.int64 or a.min() < 0 or a.max() >= n_taxa:
            raise ValueError("Invalid packed taxonomy indices")
    seq = np.repeat(np.arange(n, dtype=np.int64), np.diff(b.seq_candidates))
    ptr = np.empty(m+1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(np.diff(b.seq_bins)[seq], out=ptr[1:])
    return (ptr, seq, b.seq_bins, b.bin_ptr, b.observed,
            np.ascontiguousarray(b.counts, dtype=np.float32), b.candidates,
            np.ascontiguousarray(b.leaves, dtype=np.int64),
            np.ascontiguousarray(b.truth, dtype=np.int64))


class CudaEvaluator:
    def __init__(self, lookup):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this worker. Use a GPU allocation and --threads 1.")
        self.torch = torch
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.lookup = lookup
        size = len(lookup.taxids)
        if (len(lookup.canonical_ranks) != 7 or lookup.taxids.shape != (size,)
                or lookup.ancestor_table.shape != (size, 7)
                or lookup.rank_idx.shape != (size,)):
            raise ValueError("CUDA V9 requires a seven-rank taxonomy lookup")
        lib = ctypes.CDLL(str(Path(__file__).with_name("_packed_v9.so")))
        self.launch = lib.perseus_cuda_v9
        self.launch.argtypes = [ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p]*15
        self.launch.restype = ctypes.c_int
        self.tables = tuple(self._upload(np.ascontiguousarray(a, dtype=d))
                            for a, d in ((lookup.taxids, np.int64),
                                         (lookup.ancestor_table, np.int64),
                                         (lookup.rank_idx, np.int8)))

    def _upload(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

    def __call__(self, batch, lookup):
        if lookup is not self.lookup:
            raise ValueError("Taxonomy changed during CUDA evaluation")
        torch = self.torch
        inputs = _inputs(batch, len(lookup.taxids))
        ptr = inputs[0]
        rows, m = int(ptr[-1]), len(ptr)-1
        with torch.cuda.device(self.device):
            arrays = tuple(self._upload(a) for a in inputs)
            out = torch.empty((rows, 22), dtype=torch.float32, device=self.device)
            labels = torch.empty((m, 7), dtype=torch.uint8, device=self.device)
            buffers = arrays + self.tables + (out, labels)
            stream = torch.cuda.current_stream(self.device)
            status = self.launch(rows, m, stream.cuda_stream,
                                 *(a.data_ptr() for a in buffers))
            if status:
                raise RuntimeError(f"perseus_cuda_v9 launch failed with CUDA error {status}")
            # Blocking copies finish the kernel on the same PyTorch stream.
            return out.cpu().numpy(), ptr, labels.cpu().numpy()
