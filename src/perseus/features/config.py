"""Resolve backend settings once, before creating extraction workers."""

import os
from dataclasses import dataclass

BACKENDS = ("cpu", "numpy", "native", "cuda")


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    backend: str = "cpu"
    batch_size: int = 128
    pair_limit: int = 131072
    policy: str = "legacy"
    diagnostics: bool = False

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown extraction backend {self.backend!r}")
        if self.policy not in ("legacy", "expanded", "audit"):
            raise ValueError("Expected legacy, audit or expanded policy")
        if self.batch_size <= 0 or self.pair_limit <= 0:
            raise ValueError("Packed capacities must be positive")

    def workers(self, threads, auto):
        if threads < 0:
            raise ValueError("--threads cannot be negative")
        if self.backend == "cuda":
            if threads > 1:
                raise ValueError("CUDA extraction supports --threads 1 or 0 (automatic)")
            return 1
        return threads or auto()


def resolve_config(
    backend=None, batch_size=None, pair_limit=None, policy=None, diagnostics=False, *, env=None
):
    env = os.environ if env is None else env

    def option(value, key, default):
        return env.get(key, default) if value is None else value

    mode = option(backend, "PERSEUS_PACKED_BACKEND", "").strip().lower()
    setting = option(policy, "PERSEUS_BATCH_POLICY", "").strip().lower()
    size = int(option(batch_size, "PERSEUS_PACKED_BATCH", 1024 if mode == "cuda" else 128))
    pairs = int(option(pair_limit, "PERSEUS_PACKED_PAIRS", 1048576 if mode == "cuda" else 131072))
    if mode and mode not in BACKENDS:
        raise ValueError(f"Unknown extraction backend {mode!r}")
    if not mode:
        mode = (
            "numpy"
            if batch_size is not None
            or "PERSEUS_PACKED_BATCH" in env
            or setting in ("expanded", "audit")
            else "cpu"
        )
    if size == 0:
        mode, size = "cpu", 128
    return FeatureConfig(
        mode,
        size,
        pairs,
        setting or ("expanded" if mode == "cuda" else "legacy"),
        diagnostics
        or setting == "audit"
        or (policy is None and "PERSEUS_BATCH_POLICY" in env and setting == "expanded"),
    )
