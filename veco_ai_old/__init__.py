"""
veco-ai package initializer.

- Avoids circular imports.
- Exposes the public API (Vectorize).
- Provides clearer errors when dependencies or imports fail.
"""

__version__ = "0.1.0"

# Attempt to import Vectorize, but fail gracefully with a helpful error.
try:
    from .veco_ai import Vectorize
except Exception as exc:
    raise ImportError(
        "Failed to import 'Vectorize' from veco_ai. "
        "Please ensure all dependencies are installed and the package structure is intact.\n"
        f"Original error: {exc}"
    ) from exc

__all__ = ["Vectorize", "__version__"]
