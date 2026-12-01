"""neroued_vectorizer -- High-precision raster-to-SVG vectorization engine (V3).

Quick start::

    import neroued_vectorizer as nv

    result = nv.vectorize("logo.png")
    result.save("output.svg")

    cfg = nv.VectorizerConfig.from_preset(nv.TracePreset.FlatLogo)
    result = nv.vectorize("logo.png", cfg)
"""

from __future__ import annotations

import os
import sys

if sys.platform == "win32":
    _dll_dir = os.environ.get("NV_DLL_DIR", "")
    if _dll_dir and os.path.isdir(_dll_dir):
        os.add_dll_directory(_dll_dir)

from importlib.metadata import PackageNotFoundError, version

from neroued_vectorizer._core import (
    PaletteMode,
    QualityMetrics,
    Rgb,
    SeamStrategy,
    TraceMethod,
    TraceMode,
    TracePreset,
    VectorizerConfig,
    VectorizerResult,
    set_log_level,
    vectorize,
)

try:
    __version__ = version("neroued-vectorizer")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "PaletteMode",
    "QualityMetrics",
    "Rgb",
    "SeamStrategy",
    "TraceMethod",
    "TraceMode",
    "TracePreset",
    "VectorizerConfig",
    "VectorizerResult",
    "set_log_level",
    "vectorize",
]
