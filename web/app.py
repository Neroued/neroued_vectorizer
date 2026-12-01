#!/usr/bin/env python3
"""Interactive Web Studio server for neroued_vectorizer.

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
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps

import neroued_vectorizer as nv

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 32 * 1024 * 1024  # 32 MB safety limit
MAX_CACHED_IMAGES = 24

PRESET_LABELS: list[tuple[str, str]] = [
    ("auto", "自动（智能分类）"),
    ("flat_logo", "扁平 Logo / 图标"),
    ("illustration", "矢量插画 / 海报"),
    ("high_fidelity_photo", "高保真照片"),
    ("low_fidelity_photo", "低保真艺术照片"),
    ("3_colors", "3 色精简"),
    ("6_colors", "6 色精简"),
    ("16_colors", "16 色精简"),
    ("shades_of_gray", "灰度层次"),
    ("bw_logo", "黑白徽标"),
    ("technical_drawing", "技术制图 / CAD"),
    ("line_art", "线稿中心线描边"),
]


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── In-Memory Image Cache & Procedural Demo Samples ──────────────────────────


class ImageStore:
    """LRU store keeping original raw bytes + EXIF-oriented 8-bit PNG preview."""

    def __init__(self, max_items: int = MAX_CACHED_IMAGES) -> None:
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_items = max_items

    def put(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传的图片为空")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="图片体积超过 32 MB 限制")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                pil_img.seek(0)
                bit_depth = 16 if pil_img.mode.startswith("I;16") else 8
                transposed = ImageOps.exif_transpose(pil_img)
                w, h = transposed.size
                channels = len(transposed.getbands())

                if bit_depth == 16:
                    arr16 = np.asarray(transposed, dtype=np.uint16)
                    arr8 = np.clip(np.rint(arr16.astype(np.float32) / 257.0), 0, 255).astype(
                        np.uint8
                    )
                    preview_img = Image.fromarray(arr8)
                elif transposed.mode in ("RGB", "RGBA", "L", "LA"):
                    preview_img = transposed
                else:
                    has_alpha = "A" in transposed.mode or "transparency" in transposed.info
                    preview_img = transposed.convert("RGBA" if has_alpha else "RGB")
                preview_bytes = _encode_png(preview_img)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="无法解码该图片格式（支持 PNG/JPG/GIF/BMP/WEBP/TIFF）"
            ) from exc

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
    """Generate crisp supersampled procedural test samples using Pillow + NumPy."""
    samples: dict[str, dict[str, Any]] = {}

    # 1. Nested Geometric Logo (320x320) — showcases Abutting vs Overlapping + primitives
    ss = 2
    s = 320 * ss
    logo = Image.new("RGB", (s, s), (245, 240, 230))
    draw = ImageDraw.Draw(logo)
    c = 160 * ss
    r1 = 128 * ss
    draw.ellipse((c - r1, c - r1, c + r1, c + r1), fill=(30, 58, 95))
    # Rotated ellipse drawn on an RGBA layer and composited cleanly
    ell_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ed = ImageDraw.Draw(ell_layer)
    ed.ellipse((c - 92 * ss, c - 54 * ss, c + 92 * ss, c + 54 * ss), fill=(230, 92, 60, 255))
    ell_layer = ell_layer.rotate(-26, resample=Image.Resampling.BICUBIC, center=(c, c))
    logo.paste(ell_layer, (0, 0), ell_layer)
    draw.polygon([(86 * ss, 224 * ss), (160 * ss, 74 * ss), (234 * ss, 224 * ss)], fill=(247, 201, 72))
    cy = 174 * ss
    draw.ellipse((c - 30 * ss, cy - 30 * ss, c + 30 * ss, cy + 30 * ss), fill=(241, 248, 238))
    draw.ellipse((c - 13 * ss, cy - 13 * ss, c + 13 * ss, cy + 13 * ss), fill=(29, 53, 87))
    logo = logo.resize((320, 320), Image.Resampling.LANCZOS)
    samples["geometric_logo"] = {
        "id": "geometric_logo",
        "name": "几何嵌套徽标",
        "desc": "对比水密法/覆盖叠层法与图元识别",
        "preset": "flat_logo",
        "filename": "geometric_logo.png",
        "bytes": _encode_png(logo),
    }

    # 2. Gradient App Icon with Transparent Cutout Corners (256x256 RGBA)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip((xx + yy) / float(w + h - 2), 0.0, 1.0)
    r = 255.0 * (1.0 - t) + 78.0 * t
    g = 107.0 * (1.0 - t) + 205.0 * t
    b = 107.0 * (1.0 - t) + 196.0 * t
    qx = np.abs(xx + 0.5 - 128.0) - (106.0 - 38.0)
    qy = np.abs(yy + 0.5 - 128.0) - (106.0 - 38.0)
    sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(
        np.maximum(qx, qy), 0.0
    ) - 38.0
    alpha = np.clip(0.5 - sdf, 0.0, 1.0)
    icon_arr = np.zeros((h, w, 4), dtype=np.uint8)
    icon_arr[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
    icon_arr[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    icon_arr[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
    icon_arr[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    icon_img = Image.fromarray(icon_arr, mode="RGBA")
    badge = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    bd = ImageDraw.Draw(badge)
    ic = 128 * ss
    bd.ellipse((ic - 54 * ss, ic - 54 * ss, ic + 54 * ss, ic + 54 * ss), fill=(255, 255, 255, 255))
    bd.polygon([(113 * ss, 98 * ss), (163 * ss, 128 * ss), (113 * ss, 158 * ss)], fill=(45, 52, 54, 255))
    badge = badge.resize((w, h), Image.Resampling.LANCZOS)
    icon_img = Image.alpha_composite(icon_img, badge)
    samples["gradient_icon"] = {
        "id": "gradient_icon",
        "name": "透明渐变图标",
        "desc": "线性渐变预提取 + 抗锯齿透明圆角",
        "preset": "illustration",
        "filename": "gradient_icon.png",
        "bytes": _encode_png(icon_img),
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
    photo = (np.stack([sr, sg, sb], axis=-1) * 255.0).astype(np.uint8)
    samples["shaded_landscape"] = {
        "id": "shaded_landscape",
        "name": "连续色调风景",
        "desc": "照片级平滑等值面与渐变提取",
        "preset": "high_fidelity_photo",
        "filename": "shaded_landscape.png",
        "bytes": _encode_png(Image.fromarray(photo, mode="RGB")),
    }

    # 4. Crisp Technical Line Art (320x240)
    sketch = Image.new("RGB", (320 * ss, 240 * ss), (255, 255, 255))
    sd = ImageDraw.Draw(sketch)
    ink = (28, 24, 24)
    sd.rectangle((28 * ss, 28 * ss, 292 * ss, 212 * ss), outline=ink, width=3 * ss)
    sd.ellipse(
        ((115 - 54) * ss, (120 - 54) * ss, (115 + 54) * ss, (120 + 54) * ss),
        outline=ink,
        width=3 * ss,
    )
    sd.line((115 * ss, 50 * ss, 115 * ss, 190 * ss), fill=ink, width=2 * ss)
    sd.line((45 * ss, 120 * ss, 185 * ss, 120 * ss), fill=ink, width=2 * ss)
    pts = [((180 + t * 1.1) * ss, (120 - 52 * math.sin(t * 0.065)) * ss) for t in range(0, 96)]
    sd.line(pts, fill=ink, width=3 * ss, joint="curve")
    sketch = sketch.resize((320, 240), Image.Resampling.LANCZOS)
    samples["line_art"] = {
        "id": "line_art",
        "name": "技术线稿图",
        "desc": "中心线提取（LineArt / TechnicalDrawing）",
        "preset": "line_art",
        "filename": "line_art.png",
        "bytes": _encode_png(sketch),
    }

    return samples


# ── FastAPI Application ──────────────────────────────────────────────────────

app = FastAPI(title="neroued_vectorizer Studio", version=nv.__version__)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

IMAGE_STORE = ImageStore()
DEMO_SAMPLES = _build_demo_samples()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/presets")
async def get_presets() -> JSONResponse:
    presets = []
    for key, label in PRESET_LABELS:
        cfg = nv.VectorizerConfig.from_preset(key)
        presets.append({"id": key, "label": label, "config": cfg.to_dict()})
    return JSONResponse(
        {
            "default_config": nv.VectorizerConfig().to_dict(),
            "presets": presets,
            "enums": {
                "modes": [
                    "auto",
                    "flat_graphic",
                    "illustration",
                    "photo",
                    "grayscale",
                    "black_and_white",
                    "line_art",
                ],
                "methods": ["auto", "abutting", "overlapping"],
                "seam_strategies": ["none", "clipped_seam_strokes", "micro_overlap"],
                "palettes": ["auto", "limited", "full_tone"],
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
        cfg = nv.VectorizerConfig.from_dict(body.get("config") or {})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"参数无效: {exc}") from exc

    try:
        res = await asyncio.to_thread(nv.vectorize, rec["raw_bytes"], cfg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"矢量化失败: {exc}") from exc

    summary = res.to_dict()
    quality = summary.pop("quality") or {
        "computed": False,
        "mean_delta_e": 0.0,
        "p95_delta_e": 0.0,
        "p99_delta_e": 0.0,
        "max_delta_e": 0.0,
        "edge_delta_e": 0.0,
        "max_alpha_error": 0.0,
        "half_scale_mean_delta_e": 0.0,
        "half_scale_p95_delta_e": 0.0,
    }
    if quality["computed"]:
        for k in (
            "mean_delta_e",
            "p95_delta_e",
            "p99_delta_e",
            "max_delta_e",
            "edge_delta_e",
            "half_scale_mean_delta_e",
            "half_scale_p95_delta_e",
        ):
            quality[k] = round(float(quality[k]), 4)
        quality["max_alpha_error"] = round(float(quality["max_alpha_error"]), 5)

    return JSONResponse(
        {
            "svg": res.svg,
            "svg_bytes": summary["svg_bytes"],
            "elapsed_ms": round(res.elapsed_ms, 2),
            "stats": {
                "width": summary["width"],
                "height": summary["height"],
                "resolved_mode": summary["resolved_mode"],
                "resolved_method": summary["resolved_method"],
                "num_shapes": summary["num_shapes"],
                "num_strokes": summary["num_strokes"],
                "num_anchors": summary["num_anchors"],
                "num_regions": summary["num_regions"],
                "num_gradients": summary["num_gradients"],
                "num_primitives": summary["num_primitives"],
                "resolved_num_colors": summary["resolved_num_colors"],
                "uses_alpha_mask": summary["uses_alpha_mask"],
                "palette": summary["palette"],
            },
            "quality": quality,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="neroued_vectorizer Visual Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()
    print(f"neroued_vectorizer Studio -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
