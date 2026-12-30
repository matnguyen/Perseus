"""Compatibility interface for existing benchmark scripts."""

from .batching import PackedEncoder as BatchEncoder
from .batching import _extend, configure

__all__ = ["BatchEncoder", "configure", "_extend"]
