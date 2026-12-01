#!/usr/bin/env python3
"""Interactive Web Studio server for neroued_vectorizer V3.

Run directly::

    python3 web/app.py
    python3 web/app.py --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import math
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

import neroued_vectorizer as nv

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 32 * 1024 * 1024  # 32 MB safety limit
MAX_CACHED_IMAGES = 24

# ── Enum <-> String Mappings ─────────────────────────────────────────────────

MODE_MAP: dict[str, nv.TraceMode] = {
    "Auto": nv.TraceMode.Auto,
    "FlatGraphic": nv.TraceMode.FlatGraphic,
    "Illustration": nv.TraceMode.Illustration,
    "Photo": nv.TraceMode.Photo,
    "Grayscale": nv.TraceMode.Grayscale,
    "BlackAndWhite": nv.TraceMode.BlackAndWhite,
    "LineArt": nv.TraceMode.LineArt,
}
MODE_NAME = {v: k for k, v in MODE_MAP.items()}

METHOD_MAP: dict[str, nv.TraceMethod] = {
    "Auto": nv.TraceMethod.Auto,
    "Abutting": nv.TraceMethod.Abutting,
    "Overlapping": nv.TraceMethod.Overlapping,
}
METHOD_NAME = {v: k for k, v in METHOD_MAP.items()}

SEAM_MAP: dict[str, nv.SeamStrategy] = {
    "None": nv.SeamStrategy.None_,
    "ClippedSeamStrokes": nv.SeamStrategy.ClippedSeamStrokes,
    "MicroOverlap": nv.SeamStrategy.MicroOverlap,
}
SEAM_NAME = {v: k for k, v in SEAM_MAP.items()}

PALETTE_MAP: dict[str, nv.PaletteMode] = {
    "Auto": nv.PaletteMode.Auto,
    "Limited": nv.PaletteMode.Limited,
    "FullTone": nv.PaletteMode.FullTone,
}
PALETTE_NAME = {v: k for k, v in PALETTE_MAP.items()}

PRESETS: list[tuple[str, str, nv.TracePreset]] = [
    ("Auto", "自动（智能分类）", nv.TracePreset.Auto),
    ("FlatLogo", "扁平 Logo / 图标", nv.TracePreset.FlatLogo),
    ("Illustration", "矢量插画 / 海报", nv.TracePreset.Illustration),
    ("HighFidelityPhoto", "高保真照片", nv.TracePreset.HighFidelityPhoto),
    ("LowFidelityPhoto", "低保真艺术照片", nv.TracePreset.LowFidelityPhoto),
    ("Colors3", "3 色精简", nv.TracePreset.Colors3),
    ("Colors6", "6 色精简", nv.TracePreset.Colors6),
    ("Colors16", "16 色精简", nv.TracePreset.Colors16),
    ("ShadesOfGray", "灰度层次", nv.TracePreset.ShadesOfGray),
    ("BlackAndWhiteLogo", "黑白徽标", nv.TracePreset.BlackAndWhiteLogo),
    ("TechnicalDrawing", "技术制图 / CAD", nv.TracePreset.TechnicalDrawing),
    ("LineArt", "线稿中心线描边", nv.TracePreset.LineArt),
]


def config_to_dict(cfg: nv.VectorizerConfig) -> dict[str, Any]:
    return {
        "mode": MODE_NAME[cfg.mode],
        "method": METHOD_NAME[cfg.method],
        "seam_strategy": SEAM_NAME[cfg.seam_strategy],
        "palette": PALETTE_NAME[cfg.palette],
        "max_colors": int(cfg.max_colors),
        "color_detail": float(cfg.color_detail),
        "threshold": int(cfg.threshold),
        "path_fidelity": float(cfg.path_fidelity),
        "corners": float(cfg.corners),
        "noise_min_area": int(cfg.noise_min_area),
        "detect_gradients": bool(cfg.detect_gradients),
        "detect_shapes": bool(cfg.detect_shapes),
        "snap_curves_to_lines": bool(cfg.snap_curves_to_lines),
        "create_fills": bool(cfg.create_fills),
        "create_strokes": bool(cfg.create_strokes),
        "max_stroke_width": float(cfg.max_stroke_width),
        "preserve_alpha": bool(cfg.preserve_alpha),
        "ignore_background": bool(cfg.ignore_background),
        "auto_grouping": bool(cfg.auto_grouping),
        "analytic_polish": bool(cfg.analytic_polish),
        "refine_face_colors": bool(cfg.refine_face_colors),
        "max_working_dim": int(cfg.max_working_dim),
        "max_threads": int(cfg.max_threads),
        "compute_quality": bool(cfg.compute_quality),
    }


def dict_to_config(data: dict[str, Any]) -> nv.VectorizerConfig:
    cfg = nv.VectorizerConfig()
    if "mode" in data:
        if data["mode"] not in MODE_MAP:
            raise ValueError(f"Unknown mode: {data['mode']}")
        cfg.mode = MODE_MAP[data["mode"]]
    if "method" in data:
        if data["method"] not in METHOD_MAP:
            raise ValueError(f"Unknown method: {data['method']}")
        cfg.method = METHOD_MAP[data["method"]]
    if "seam_strategy" in data:
        if data["seam_strategy"] not in SEAM_MAP:
            raise ValueError(f"Unknown seam_strategy: {data['seam_strategy']}")
        cfg.seam_strategy = SEAM_MAP[data["seam_strategy"]]
    if "palette" in data:
        if data["palette"] not in PALETTE_MAP:
            raise ValueError(f"Unknown palette: {data['palette']}")
        cfg.palette = PALETTE_MAP[data["palette"]]

    int_fields = ("max_colors", "threshold", "noise_min_area", "max_working_dim", "max_threads")
    float_fields = ("color_detail", "path_fidelity", "corners", "max_stroke_width")
    bool_fields = (
        "detect_gradients",
        "detect_shapes",
        "snap_curves_to_lines",
        "create_fills",
        "create_strokes",
        "preserve_alpha",
        "ignore_background",
        "auto_grouping",
        "analytic_polish",
        "refine_face_colors",
        "compute_quality",
    )
    for k in int_fields:
        if k in data:
            setattr(cfg, k, int(data[k]))
    for k in float_fields:
        if k in data:
            setattr(cfg, k, float(data[k]))
    for k in bool_fields:
        if k in data:
            setattr(cfg, k, bool(data[k]))
    return cfg


# ── In-Memory Image Cache & Procedural Demo Samples ──────────────────────────


class ImageStore:
    """Thread-safe-enough LRU store keeping raw bytes + browser-safe PNG preview."""

    def __init__(self, max_items: int = MAX_CACHED_IMAGES) -> None:
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_items = max_items

    def put(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传的图片为空")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="图片体积超过 32 MB 限制")

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        mat = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if mat is None or mat.size == 0:
            # Fallback for formats OpenCV lacks on Linux (e.g., GIF)
            try:
                import io
                from PIL import Image

                with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                    pil_im.seek(0)
                    rgba = np.array(pil_im.convert("RGBA"), dtype=np.uint8)
                    mat = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
            except Exception:
                mat = None
        if mat is None or mat.size == 0:
            raise HTTPException(
                status_code=400, detail="无法解码该图片格式（支持 PNG/JPG/GIF/BMP/WEBP/TIFF）"
            )

        bit_depth = 16 if mat.dtype == np.uint16 else 8
        channels = 1 if mat.ndim == 2 else mat.shape[2]

        # Build an EXIF-oriented, browser-displayable 8-bit PNG preview while keeping raw_bytes
        # untouched for C++ ICC / 16-bit / EXIF loading inside neroued_vectorizer.
        preview_bytes: bytes | None = None
        h, w = mat.shape[:2]
        if bit_depth == 8:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                    transposed = ImageOps.exif_transpose(pil_img)
                    w, h = transposed.size
                    out_buf = io.BytesIO()
                    transposed.save(out_buf, format="PNG")
                    preview_bytes = out_buf.getvalue()
            except Exception:
                preview_bytes = None

        if preview_bytes is None:
            preview_mat = mat
            if preview_mat.dtype == np.uint16:
                preview_mat = np.clip(
                    np.rint(preview_mat.astype(np.float32) / 257.0), 0, 255
                ).astype(np.uint8)
            elif preview_mat.dtype != np.uint8:
                preview_mat = np.clip(preview_mat, 0, 255).astype(np.uint8)
            ok, png_buf = cv2.imencode(".png", preview_mat)
            if not ok:
                raise HTTPException(status_code=500, detail="预览图编码失败")
            preview_bytes = png_buf.tobytes()

        preview_b64 = base64.b64encode(preview_bytes).decode("ascii")

        image_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
        record = {
            "image_id": image_id,
            "filename": filename or "image.png",
            "width": int(w),
            "height": int(h),
            "channels": int(channels),
            "bit_depth": int(bit_depth),
            "size_bytes": len(raw_bytes),
            "preview_url": f"data:image/png;base64,{preview_b64}",
            "raw_bytes": raw_bytes,
        }
        self._items[image_id] = record
        self._items.move_to_end(image_id)
        while len(self._items) > self._max_items:
            self._items.popitem(last=False)
        return self._public_meta(record)

    def get(self, image_id: str) -> dict[str, Any]:
        rec = self._items.get(image_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="图片会话已过期，请重新上传或选择示例")
        self._items.move_to_end(image_id)
        return rec

    @staticmethod
    def _public_meta(rec: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if k != "raw_bytes"}


def _build_demo_samples() -> dict[str, dict[str, Any]]:
    """Generate crisp procedural test samples covering logos, gradients, photos, and line art."""
    samples: dict[str, dict[str, Any]] = {}

    # 1. Nested Geometric Logo (320x320) — showcases Abutting vs Overlapping + primitives
    logo = np.full((320, 320, 3), (230, 240, 245), dtype=np.uint8)
    cv2.circle(logo, (160, 160), 128, (95, 58, 30), -1, cv2.LINE_AA)
    cv2.ellipse(logo, (160, 160), (92, 54), 26, 0, 360, (60, 92, 230), -1, cv2.LINE_AA)
    tri = np.array([[86, 224], [160, 74], [234, 224]], dtype=np.int32)
    cv2.fillPoly(logo, [tri], (72, 201, 247), cv2.LINE_AA)
    cv2.circle(logo, (160, 174), 30, (238, 248, 241), -1, cv2.LINE_AA)
    cv2.circle(logo, (160, 174), 13, (87, 53, 29), -1, cv2.LINE_AA)
    _, buf = cv2.imencode(".png", logo)
    samples["geometric_logo"] = {
        "id": "geometric_logo",
        "name": "几何嵌套徽标",
        "desc": "对比水密法/覆盖叠层法与图元识别",
        "preset": "FlatLogo",
        "filename": "geometric_logo.png",
        "bytes": buf.tobytes(),
    }

    # 2. Gradient App Icon with Transparent Cutout Corners (256x256 BGRA)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip((xx + yy) / float(w + h - 2), 0.0, 1.0)
    r = 255.0 * (1.0 - t) + 78.0 * t
    g = 107.0 * (1.0 - t) + 205.0 * t
    b = 107.0 * (1.0 - t) + 196.0 * t
    # Rounded square SDF alpha mask
    qx = np.abs(xx + 0.5 - 128.0) - (106.0 - 38.0)
    qy = np.abs(yy + 0.5 - 128.0) - (106.0 - 38.0)
    sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(
        np.maximum(qx, qy), 0.0
    ) - 38.0
    alpha = np.clip(0.5 - sdf, 0.0, 1.0)
    icon = np.zeros((h, w, 4), dtype=np.uint8)
    icon[:, :, 0] = np.clip(b, 0, 255).astype(np.uint8)
    icon[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    icon[:, :, 2] = np.clip(r, 0, 255).astype(np.uint8)
    icon[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    # White badge + play triangle
    cv2.circle(icon, (128, 128), 54, (255, 255, 255, 255), -1, cv2.LINE_AA)
    play = np.array([[113, 98], [163, 128], [113, 158]], dtype=np.int32)
    cv2.fillPoly(icon, [play], (54, 52, 45, 255), cv2.LINE_AA)
    _, buf = cv2.imencode(".png", icon)
    samples["gradient_icon"] = {
        "id": "gradient_icon",
        "name": "透明渐变图标",
        "desc": "线性渐变预提取 + 抗锯齿透明圆角",
        "preset": "Illustration",
        "filename": "gradient_icon.png",
        "bytes": buf.tobytes(),
    }

    # 3. Continuous-Tone Shaded Sunset Landscape (320x240)
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sr = np.clip(0.92 - 0.52 * yy / h + 0.08 * np.sin(xx / 45.0), 0, 1)
    sg = np.clip(0.62 - 0.30 * yy / h + 0.10 * np.cos(yy / 40.0), 0, 1)
    sb = np.clip(0.38 + 0.44 * yy / h, 0, 1)
    dx, dy = (xx - 220.0) / 44.0, (yy - 76.0) / 44.0
    d2 = dx * dx + dy * dy
    sun = d2 < 1.0
    dz = np.sqrt(np.maximum(0.0, 1.0 - d2[sun]))
    lit = np.maximum(0.0, -0.35 * dx[sun] - 0.45 * dy[sun] + 0.82 * dz)
    sr[sun] = np.clip(0.45 + 0.55 * lit, 0, 1)
    sg[sun] = np.clip(0.28 + 0.55 * lit, 0, 1)
    sb[sun] = np.clip(0.12 + 0.25 * lit, 0, 1)
    m1 = yy > (145.0 + 26.0 * np.sin(xx / 52.0) + 12.0 * np.cos(xx / 19.0))
    sr[m1] = np.clip(0.14 + 0.22 * (yy[m1] - 120.0) / 120.0, 0, 1)
    sg[m1] = np.clip(0.26 + 0.18 * (yy[m1] - 120.0) / 120.0, 0, 1)
    sb[m1] = np.clip(0.34 + 0.15 * (yy[m1] - 120.0) / 120.0, 0, 1)
    m2 = yy > (184.0 + 18.0 * np.cos(xx / 36.0))
    sr[m2] = 0.09
    sg[m2] = 0.15
    sb[m2] = 0.21
    photo = (np.stack([sb, sg, sr], axis=-1) * 255.0).astype(np.uint8)
    _, buf = cv2.imencode(".png", photo)
    samples["shaded_landscape"] = {
        "id": "shaded_landscape",
        "name": "连续色调风景",
        "desc": "照片级平滑等值面与渐变提取",
        "preset": "HighFidelityPhoto",
        "filename": "shaded_landscape.png",
        "bytes": buf.tobytes(),
    }

    # 4. Crisp Technical Line Art (320x240)
    sketch = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.rectangle(sketch, (28, 28), (292, 212), (24, 24, 28), 3, cv2.LINE_AA)
    cv2.circle(sketch, (115, 120), 54, (24, 24, 28), 3, cv2.LINE_AA)
    cv2.line(sketch, (115, 50), (115, 190), (24, 24, 28), 2, cv2.LINE_AA)
    cv2.line(sketch, (45, 120), (185, 120), (24, 24, 28), 2, cv2.LINE_AA)
    pts = np.array(
        [[int(180 + t * 1.1), int(120 - 52 * math.sin(t * 0.065))] for t in range(0, 96)],
        dtype=np.int32,
    )
    cv2.polylines(sketch, [pts], False, (24, 24, 28), 3, cv2.LINE_AA)
    _, buf = cv2.imencode(".png", sketch)
    samples["line_art"] = {
        "id": "line_art",
        "name": "技术线稿图",
        "desc": "中心线提取（LineArt / TechnicalDrawing）",
        "preset": "LineArt",
        "filename": "line_art.png",
        "bytes": buf.tobytes(),
    }

    return samples


# ── FastAPI Application ──────────────────────────────────────────────────────

app = FastAPI(title="neroued_vectorizer V3 Studio", version="3.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

IMAGE_STORE = ImageStore()
DEMO_SAMPLES = _build_demo_samples()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/presets")
async def get_presets() -> JSONResponse:
    presets = []
    for key, label, enum_val in PRESETS:
        cfg = nv.VectorizerConfig.from_preset(enum_val)
        presets.append({"id": key, "label": label, "config": config_to_dict(cfg)})
    return JSONResponse(
        {
            "default_config": config_to_dict(nv.VectorizerConfig()),
            "presets": presets,
            "enums": {
                "modes": list(MODE_MAP.keys()),
                "methods": list(METHOD_MAP.keys()),
                "seam_strategies": list(SEAM_MAP.keys()),
                "palettes": list(PALETTE_MAP.keys()),
            },
        }
    )


@app.get("/api/samples")
async def list_samples() -> JSONResponse:
    return JSONResponse(
        {
            "samples": [
                {
                    "id": s["id"],
                    "name": s["name"],
                    "desc": s["desc"],
                    "preset": s["preset"],
                }
                for s in DEMO_SAMPLES.values()
            ]
        }
    )


@app.post("/api/samples/{sample_id}")
async def load_sample(sample_id: str) -> JSONResponse:
    sample = DEMO_SAMPLES.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail=f"未知示例: {sample_id}")
    meta = IMAGE_STORE.put(sample["bytes"], sample["filename"])
    meta["recommended_preset"] = sample["preset"]
    return JSONResponse(meta)


@app.post("/api/upload")
async def upload_image(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        b64 = body.get("image_b64", "")
        filename = body.get("filename", "upload.png")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Base64 解码失败: {exc}") from exc
    else:
        raw = await request.body()
        filename = request.headers.get("x-filename", "upload.png")

    meta = IMAGE_STORE.put(raw, filename)
    return JSONResponse(meta)


@app.post("/api/vectorize")
async def vectorize_endpoint(request: Request) -> JSONResponse:
    body = await request.json()
    image_id = body.get("image_id")
    if not image_id:
        raise HTTPException(status_code=400, detail="缺少 image_id")
    rec = IMAGE_STORE.get(image_id)

    try:
        cfg = dict_to_config(body.get("config") or {})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"参数无效: {exc}") from exc

    def _run() -> tuple[nv.VectorizerResult, float]:
        t0 = time.perf_counter()
        res = nv.vectorize(rec["raw_bytes"], cfg)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, elapsed_ms

    try:
        res, elapsed_ms = await asyncio.to_thread(_run)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"矢量化失败: {exc}") from exc

    palette_hex = []
    for rgb in res.palette:
        r8, g8, b8 = rgb.to_rgb255()
        palette_hex.append(f"#{r8:02x}{g8:02x}{b8:02x}")

    q = res.quality
    quality = {
        "computed": bool(q.computed),
        "mean_delta_e": round(float(q.mean_delta_e), 4),
        "p95_delta_e": round(float(q.p95_delta_e), 4),
        "p99_delta_e": round(float(q.p99_delta_e), 4),
        "max_delta_e": round(float(q.max_delta_e), 4),
        "edge_delta_e": round(float(q.edge_delta_e), 4),
        "max_alpha_error": round(float(q.max_alpha_error), 5),
        "half_scale_mean_delta_e": round(float(q.half_scale_mean_delta_e), 4),
        "half_scale_p95_delta_e": round(float(q.half_scale_p95_delta_e), 4),
    }

    return JSONResponse(
        {
            "svg": res.svg_content,
            "svg_bytes": len(res.svg_content.encode("utf-8")),
            "elapsed_ms": round(elapsed_ms, 2),
            "stats": {
                "width": res.width,
                "height": res.height,
                "resolved_mode": MODE_NAME[res.resolved_mode],
                "resolved_method": METHOD_NAME[res.resolved_method],
                "num_shapes": res.num_shapes,
                "num_strokes": res.num_strokes,
                "num_anchors": res.num_anchors,
                "num_regions": res.num_regions,
                "num_gradients": res.num_gradients,
                "num_primitives": res.num_primitives,
                "resolved_num_colors": res.resolved_num_colors,
                "uses_alpha_mask": res.uses_alpha_mask,
                "palette": palette_hex,
            },
            "quality": quality,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="neroued_vectorizer V3 Visual Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()
    print(f"neroued_vectorizer V3 Studio -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
