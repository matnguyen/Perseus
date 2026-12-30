"""Coalesce V9 CUDA transfers. One evaluator per serial extraction worker."""
import numpy as np

from .packed_cuda import CudaEvaluator, _inputs


def _capacity(size):
    return 1 << (int(size) - 1).bit_length()


def _layout(inputs):
    offsets = []
    end = 0
    for a in inputs:
        start = (end + 7) & ~7
        offsets.append(start)
        end = start + a.nbytes
    return offsets, end


def _stage(dst, offsets, inputs):
    for start, a in zip(offsets, inputs, strict=True):
        # V9 accepts strided offsets and indices. Materialize in C order.
        dst[start:start+a.nbytes] = np.ascontiguousarray(a).reshape(-1).view(np.uint8)


def _results(host, ptr):
    rows, m = int(ptr[-1]), len(ptr) - 1
    split = rows * 22 * 4
    features = host[:split].view(np.float32).reshape(rows, 22)
    labels = host[split:split+m*7].reshape(m, 7)
    return features, ptr, labels


class CudaEvaluatorV10(CudaEvaluator):
    """Use the V9 shared object, taxonomy tables, validation and pointer order."""

    def __init__(self, lookup):
        super().__init__(lookup)
        self._in_capacity = self._out_capacity = 0
        self._table_ptrs = tuple(t.data_ptr() for t in self.tables)

    def _reserve(self, in_size, out_size):
        torch = self.torch
        if in_size > self._in_capacity:
            size = _capacity(in_size)
            self._host_in = torch.empty(size, dtype=torch.uint8, device="cpu",
                                        pin_memory=True)
            self._in_bytes = self._host_in.numpy()
            self._dev_in = torch.empty(size, dtype=torch.uint8, device=self.device)
            self._in_capacity = size
        if out_size > self._out_capacity:
            size = _capacity(out_size)
            self._dev_out = torch.empty(size, dtype=torch.uint8, device=self.device)
            self._out_capacity = size

    def __call__(self, batch, lookup):
        if lookup is not self.lookup:
            raise ValueError("Taxonomy changed during CUDA evaluation")
        inputs = _inputs(batch, len(lookup.taxids))
        ptr = inputs[0]
        rows, m = int(ptr[-1]), len(ptr) - 1
        offsets, in_size = _layout(inputs)
        split = rows * 22 * 4
        out_size = split + m * 7
        torch = self.torch
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            self._reserve(in_size, out_size)
            _stage(self._in_bytes, offsets, inputs)
            # Give each returned pair its own storage. PyTorch can recycle it
            # once both NumPy views have been released by the caller.
            host_out = torch.empty(out_size, dtype=torch.uint8, device="cpu",
                                   pin_memory=True)
            base = self._dev_in.data_ptr()
            out = self._dev_out.data_ptr()
            addresses = tuple(base + offset for offset in offsets)
            try:
                self._dev_in[:in_size].copy_(self._host_in[:in_size],
                                             non_blocking=True)
                status = self.launch(rows, m, stream.cuda_stream, *addresses,
                                     *self._table_ptrs, out, out + split)
                if status:
                    raise RuntimeError(f"perseus_cuda_v9 launch failed with CUDA error {status}")
                host_out.copy_(self._dev_out[:out_size], non_blocking=True)
            finally:
                # Also drain queued work on an error before buffers can be reused.
                stream.synchronize()
            return _results(host_out.numpy(), ptr)