"""Compatibility interface for existing benchmark scripts."""
from .batching import PackedEncoder as BatchEncoder, configure, _extend
__all__ = ["BatchEncoder", "configure", "_extend"]
