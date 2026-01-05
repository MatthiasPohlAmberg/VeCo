"""
veco_ai package initializer.

- Avoids circular imports.
- Exposes the public API (Vectorize).
"""

__version__ = "0.2.0"

try:
    from .veco_ai import Vectorize
except Exception as exc:
    raise ImportError(
        "Failed to import 'Vectorize' from veco_ai.veco_ai. "
        "Please ensure all dependencies are installed and the package structure is intact.\n"
        f"Original error: {exc}"
    ) from exc

__all__ = ["Vectorize", "__version__"]
