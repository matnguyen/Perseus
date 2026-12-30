"""
CUDA backend for packed lineage-aware feature extraction.

Uses persistent GPU taxonomy tables, reusable device buffers,
pinned host memory and consolidated asynchronous transfers.

Imported only when the CUDA backend is explicitly selected.
"""

import ctypes
from pathlib import Path

import numpy as np


# ============================================================
# Input preparation and validation
# ============================================================

def _inputs(b, n_taxa):
    """
    Validate packed batch dimensions and construct the
    numerical inputs required by the CUDA kernel.
    """

    n = len(b.seq_bins) - 1
    m = len(b.candidates)

    if (
        n <= 0
        or b.truth.shape != (n, 7)
        or b.leaves.shape != (m,)
        or b.counts.shape != b.observed.shape
        or b.seq_candidates.shape != (n + 1,)
    ):
        raise ValueError(
            "Inconsistent packed batch shapes"
        )

    # Validate sequence, candidate and observation offsets.

    for a, end in (
        (b.seq_bins, len(b.bin_ptr) - 1),
        (b.seq_candidates, m),
        (b.bin_ptr, len(b.observed)),
    ):

        if (
            a.ndim != 1
            or a.dtype != np.int64
            or not a.size
            or a[0] != 0
            or a[-1] != end
            or np.any(a[1:] <= a[:-1])
        ):
            raise ValueError(
                "Invalid packed offsets"
            )

    # Validate taxonomy indices.

    for a in (
        b.observed,
        b.candidates,
    ):

        if (
            a.ndim != 1
            or a.dtype != np.int64
            or a.min() < 0
            or a.max() >= n_taxa
        ):
            raise ValueError(
                "Invalid packed taxonomy indices"
            )

    # Associate each candidate with its sequence.

    seq = np.repeat(
        np.arange(n, dtype=np.int64),
        np.diff(b.seq_candidates),
    )

    # Construct candidate output offsets.

    ptr = np.empty(
        m + 1,
        dtype=np.int64,
    )

    ptr[0] = 0

    np.cumsum(
        np.diff(b.seq_bins)[seq],
        out=ptr[1:],
    )

    return (
        ptr,
        seq,
        b.seq_bins,
        b.bin_ptr,
        b.observed,
        np.ascontiguousarray(
            b.counts,
            dtype=np.float32,
        ),
        b.candidates,
        np.ascontiguousarray(
            b.leaves,
            dtype=np.int64,
        ),
        np.ascontiguousarray(
            b.truth,
            dtype=np.int64,
        ),
    )


# ============================================================
# Buffer management
# ============================================================

def _capacity(size):
    """
    Round buffer capacity up to the next power of two.
    """

    return 1 << (int(size) - 1).bit_length()


def _layout(inputs):
    """
    Compute eight-byte-aligned offsets for packed input arrays.
    """

    offsets = []
    end = 0

    for a in inputs:

        start = (end + 7) & ~7

        offsets.append(start)

        end = start + a.nbytes

    return offsets, end


def _stage(dst, offsets, inputs):
    """
    Copy input arrays into a contiguous pinned host buffer.
    """

    for start, a in zip(
        offsets,
        inputs,
        strict=True,
    ):

        dst[start:start + a.nbytes] = (
            np.ascontiguousarray(a)
            .reshape(-1)
            .view(np.uint8)
        )


def _results(host, ptr):
    """
    Reconstruct feature and label views from a consolidated
    device-to-host transfer.
    """

    rows = int(ptr[-1])
    m = len(ptr) - 1

    split = rows * 22 * 4

    features = (
        host[:split]
        .view(np.float32)
        .reshape(rows, 22)
    )

    labels = (
        host[split:split + m * 7]
        .reshape(m, 7)
    )

    return features, ptr, labels


# ============================================================
# CUDA feature evaluator
# ============================================================

class CudaEvaluator:
    """
    Evaluate packed lineage-aware features on an NVIDIA GPU.

    Taxonomy tables remain resident on the GPU throughout
    the lifetime of the evaluator.

    Each batch requires:
        - One host-to-device input transfer.
        - One CUDA kernel launch.
        - One device-to-host output transfer.
        - One stream synchronization.

    Designed for serial use within an extraction worker.
    """

    def __init__(self, lookup):

        import torch

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA requested but unavailable in this worker. "
                "Use a GPU allocation and --threads 1."
            )

        self.torch = torch

        self.device = torch.device(
            "cuda",
            torch.cuda.current_device(),
        )

        self.lookup = lookup

        size = len(lookup.taxids)

        # ----------------------------------------------------
        # Validate taxonomy lookup dimensions.
        # ----------------------------------------------------

        if (
            len(lookup.canonical_ranks) != 7
            or lookup.taxids.shape != (size,)
            or lookup.ancestor_table.shape != (size, 7)
            or lookup.rank_idx.shape != (size,)
        ):

            raise ValueError(
                "CUDA requires a seven-rank taxonomy lookup"
            )

        # ----------------------------------------------------
        # Load compiled CUDA shared library.
        # ----------------------------------------------------

        library_path = Path(__file__).parent.parent.joinpath(
            "_packed_cuda.so"
        )

        if not library_path.is_file():

            raise RuntimeError(
                f"CUDA backend library not found: {library_path}. "
                "Compile packed_cuda.cu before selecting CUDA."
            )

        self.lib = ctypes.CDLL(
            str(library_path)
        )

        self.launch = self.lib.perseus_packed_cuda

        self.launch.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
        ] + [
            ctypes.c_void_p
        ] * 15

        self.launch.restype = ctypes.c_int

        # ----------------------------------------------------
        # Upload persistent taxonomy tables.
        # ----------------------------------------------------

        self.tables = tuple(
            self._upload(
                np.ascontiguousarray(
                    a,
                    dtype=dtype,
                )
            )
            for a, dtype in (
                (lookup.taxids, np.int64),
                (lookup.ancestor_table, np.int64),
                (lookup.rank_idx, np.int8),
            )
        )

        self._table_ptrs = tuple(
            t.data_ptr()
            for t in self.tables
        )

        # ----------------------------------------------------
        # Initialize reusable buffer capacities.
        # ----------------------------------------------------

        self._in_capacity = 0
        self._out_capacity = 0

    # ========================================================
    # Persistent taxonomy uploads
    # ========================================================

    def _upload(self, a):
        """
        Upload a contiguous taxonomy array to the GPU.
        """

        return (
            self.torch
            .from_numpy(
                np.ascontiguousarray(a)
            )
            .to(self.device)
        )

    # ========================================================
    # Reusable host and device buffer allocation
    # ========================================================

    def _reserve(
        self,
        in_size,
        out_size,
    ):
        """
        Grow reusable buffers when the current batch exceeds
        their allocated capacity.
        """

        torch = self.torch

        # ----------------------------------------------------
        # Input buffers.
        # ----------------------------------------------------

        if in_size > self._in_capacity:

            size = _capacity(in_size)

            self._host_in = torch.empty(
                size,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )

            self._in_bytes = self._host_in.numpy()

            self._dev_in = torch.empty(
                size,
                dtype=torch.uint8,
                device=self.device,
            )

            self._in_capacity = size

        # ----------------------------------------------------
        # Output device buffer.
        # ----------------------------------------------------

        if out_size > self._out_capacity:

            size = _capacity(out_size)

            self._dev_out = torch.empty(
                size,
                dtype=torch.uint8,
                device=self.device,
            )

            self._out_capacity = size

    # ========================================================
    # Packed CUDA evaluation
    # ========================================================

    def __call__(
        self,
        batch,
        lookup,
    ):
        """
        Compute packed feature matrices and rank labels.

        Returns
        -------
        features : np.ndarray
            Float32 array of shape (candidate_bins, 22).

        ptr : np.ndarray
            Int64 candidate output offsets.

        labels : np.ndarray
            Uint8 array of shape (candidates, 7).
        """

        if lookup is not self.lookup:

            raise ValueError(
                "Taxonomy changed during CUDA evaluation"
            )

        torch = self.torch

        # ----------------------------------------------------
        # Prepare numerical inputs.
        # ----------------------------------------------------

        inputs = _inputs(
            batch,
            len(lookup.taxids),
        )

        ptr = inputs[0]

        rows = int(ptr[-1])
        m = len(ptr) - 1

        offsets, in_size = _layout(inputs)

        # Float32 features followed by uint8 labels.

        split = rows * 22 * 4

        out_size = split + m * 7

        with torch.cuda.device(self.device):

            stream = torch.cuda.current_stream(
                self.device
            )

            # ------------------------------------------------
            # Reserve reusable device and pinned input buffers.
            # ------------------------------------------------

            self._reserve(
                in_size,
                out_size,
            )

            _stage(
                self._in_bytes,
                offsets,
                inputs,
            )

            # ------------------------------------------------
            # Allocate independent pinned output storage.
            #
            # Previously returned NumPy views must remain valid
            # when subsequent batches reuse device buffers.
            # ------------------------------------------------

            host_out = torch.empty(
                out_size,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )

            # ------------------------------------------------
            # Construct device pointers into packed buffers.
            # ------------------------------------------------

            base = self._dev_in.data_ptr()

            out = self._dev_out.data_ptr()

            addresses = tuple(
                base + offset
                for offset in offsets
            )

            try:

                # --------------------------------------------
                # Consolidated host-to-device transfer.
                # --------------------------------------------

                self._dev_in[:in_size].copy_(
                    self._host_in[:in_size],
                    non_blocking=True,
                )

                # --------------------------------------------
                # Launch CUDA feature extraction kernel.
                # --------------------------------------------

                status = self.launch(
                    rows,
                    m,
                    stream.cuda_stream,
                    *addresses,
                    *self._table_ptrs,
                    out,
                    out + split,
                )

                if status:

                    raise RuntimeError(
                        "perseus_packed_cuda launch failed "
                        f"with CUDA error {status}"
                    )

                # --------------------------------------------
                # Consolidated device-to-host transfer.
                # --------------------------------------------

                host_out.copy_(
                    self._dev_out[:out_size],
                    non_blocking=True,
                )

            finally:

                # Complete queued operations before the CPU
                # consumes results or buffers are reused.

                stream.synchronize()

            return _results(
                host_out.numpy(),
                ptr,
            )