"""neroued_vectorizer -- High-precision raster-to-SVG vectorization engine.

Quick start::

    import neroued_vectorizer as nv
    from pathlib import Path

    # Zero-config tracing from path, bytes, PIL.Image, or RGB/RGBA NumPy array:
    svg = nv.vectorize("logo.png").svg
    res = nv.vectorize(Path("avatar.webp"), preset="illustration", max_working_dim=1280)
    res.save("avatar.svg")

    # OpenCV BGR arrays:
    res = nv.vectorize(cv2_mat, color_order="bgr")
"""

from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

if sys.platform == "win32":
    _dll_dir = os.environ.get("NV_DLL_DIR", "")
    if _dll_dir and os.path.isdir(_dll_dir):
        os.add_dll_directory(_dll_dir)

import numpy as np

from neroued_vectorizer import _core
from neroued_vectorizer._core import (
    LogLevel,
    PaletteMode,
    QualityMetrics,
    Rgb,
    SeamStrategy,
    TraceMethod,
    TraceMode,
    TracePreset,
    VectorizerConfig,
    VectorizerResult,
    list_presets,
    set_log_level,
)

try:
    __version__ = version("neroued-vectorizer")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

_DEFAULT_CONFIG = VectorizerConfig()


def _is_pil_image(obj: Any) -> bool:
    return (
        not isinstance(obj, np.ndarray)
        and hasattr(obj, "convert")
        and hasattr(obj, "mode")
        and hasattr(obj, "size")
        and callable(obj.convert)
    )


def _pil_to_array(img: Any) -> np.ndarray:
    mode = str(img.mode)
    if mode == "L":
        return np.asarray(img, dtype=np.uint8)
    if mode.startswith("I;16"):
        return np.asarray(img, dtype=np.uint16)
    if mode in ("RGB", "RGBA"):
        return np.asarray(img, dtype=np.uint8)
    has_alpha = "A" in mode or "transparency" in (getattr(img, "info", None) or {})
    target_mode = "RGBA" if has_alpha else "RGB"
    return np.asarray(img.convert(target_mode), dtype=np.uint8)


def vectorize(
    image: str | os.PathLike[str] | bytes | bytearray | memoryview | np.ndarray | Any,
    config: VectorizerConfig | None = None,
    *,
    preset: TracePreset | str | None = None,
    color_order: Literal["rgb", "bgr"] = "rgb",
    **overrides: Any,
) -> VectorizerResult:
    """Vectorize a raster image into a clean standalone SVG.

    Parameters
    ----------
    image:
        File path (``str`` or ``os.PathLike``), encoded image bytes
        (``bytes`` / ``bytearray`` / ``memoryview`` in PNG, JPEG, GIF, WebP, BMP, TIFF),
        ``PIL.Image.Image``, or a ``numpy.ndarray`` (``uint8`` or ``uint16``,
        shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``, or ``(H, W, 4)``).
    config:
        Optional pre-built :class:`VectorizerConfig`. Cannot be combined with ``preset``.
    preset:
        Optional built-in preset (:class:`TracePreset` or preset name from
        :func:`list_presets`).
    color_order:
        Channel order for 3/4-channel ``numpy.ndarray`` inputs: ``"rgb"`` (default,
        matching Pillow / PyTorch / matplotlib) or ``"bgr"`` (for OpenCV ``cv2`` arrays).
        Ignored for encoded files/bytes and ``PIL.Image`` inputs.
    **overrides:
        Keyword overrides applied on top of ``config`` or ``preset`` without mutating
        the caller's config object (e.g. ``max_working_dim=1280``, ``max_threads=4``).
    """
    if config is not None and preset is not None:
        raise ValueError("Pass either 'config' or 'preset', not both.")

    if config is not None:
        cfg = config.copy(**overrides) if overrides else config
    elif preset is not None:
        base = VectorizerConfig.from_preset(preset)
        cfg = base.copy(**overrides) if overrides else base
    elif overrides:
        cfg = VectorizerConfig(**overrides)
    else:
        cfg = _DEFAULT_CONFIG

    effective_order = color_order
    if isinstance(image, os.PathLike):
        raw_path = os.fspath(image)
        src: Any = os.fsdecode(raw_path) if isinstance(raw_path, bytes) else raw_path
    elif _is_pil_image(image):
        src = _pil_to_array(image)
        effective_order = "rgb"
    else:
        src = image

    return _core.vectorize(src, cfg, effective_order)


__all__ = [
    "__version__",
    "LogLevel",
    "PaletteMode",
    "QualityMetrics",
    "Rgb",
    "SeamStrategy",
    "TraceMethod",
    "TraceMode",
    "TracePreset",
    "VectorizerConfig",
    "VectorizerResult",
    "list_presets",
    "set_log_level",
    "vectorize",
]
