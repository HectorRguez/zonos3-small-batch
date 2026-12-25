"""High-throughput offline batch synthesis engine for Zyphra/ZONOS3-Small."""
from __future__ import annotations

__all__ = ["BatchEngine", "__version__"]
__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "BatchEngine":
        from .engine import BatchEngine

        return BatchEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
