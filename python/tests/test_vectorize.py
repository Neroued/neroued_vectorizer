"""Public Python API contract and multi-format wheel smoke tests."""

from __future__ import annotations

import base64
import io
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

import numpy as np
import pytest

import neroued_vectorizer as nv

# 48 x 32 opaque PNG with two vertical gray regions.
PNG_IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAADAAAAAgCAIAAADbtmxLAAAAqElEQVRYCa3BAQEAAAiDMCxC/yjEssS3U1moWDiV"
    "hYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqF"
    "U1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1mo"
    "WDiVhYqFB7fPVmE9YJADAAAAAElFTkSuQmCC"
)

# Minimal 2 x 2 GIF89a: idx 0 transparent, idx 1 = RGB(220, 40, 30); pixels = [0, 1, 1, 0].
GIF_IMAGE = bytes(
    [
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61,
        0x02, 0x00, 0x02, 0x00, 0x80, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xDC, 0x28, 0x1E,
        0x21, 0xF9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00,
        0x02, 0x03, 0x44, 0x02, 0x05, 0x00,
        0x3B,
    ]
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def assert_image_result(result: nv.VectorizerResult, expected_size: tuple[int, int] = (48, 32)):
    w, h = expected_size
    assert (result.width, result.height) == (w, h)
    assert result.num_shapes > 0
    assert result.palette
    assert len(result.palette_hex) == len(result.palette)
    assert all(c.startswith("#") and len(c) == 7 for c in result.palette_hex)
    assert result.elapsed_ms >= 0.0
    assert str(result) == result.svg
    assert result.to_bytes() == result.svg.encode("utf-8")
    assert len(result) == len(result.svg)

    root = ET.fromstring(result.svg)
    assert root.tag == f"{SVG_NS}svg"
    assert float(root.attrib["width"]) == w
    assert float(root.attrib["height"]) == h
    assert [float(value) for value in root.attrib["viewBox"].split()] == [0, 0, w, h]
    paths = root.findall(f".//{SVG_NS}path")
    rects = root.findall(f".//{SVG_NS}rect")
    circles = root.findall(f".//{SVG_NS}circle")
    assert paths or rects or circles
    assert all(path.attrib.get("d") for path in paths)


def test_default_vectorize_and_metadata():
    assert isinstance(nv.__version__, str) and nv.__version__
    result = nv.vectorize(PNG_IMAGE)
    assert_image_result(result)
    assert not result.quality.computed
    summary = result.to_dict()
    assert json.loads(json.dumps(summary))["width"] == 48
    assert summary["quality"] is None
    assert "VectorizerResult(" in repr(result)


def test_logging_api():
    nv.set_log_level(nv.LogLevel.Warn)
    nv.set_log_level("error")
    nv.set_log_level("warn")
    with pytest.raises(ValueError):
        nv.set_log_level("not_a_level")


@pytest.mark.parametrize("method", [nv.TraceMethod.Abutting, nv.TraceMethod.Overlapping])
def test_methods_and_quality(method):
    result = nv.vectorize(PNG_IMAGE, method=method, compute_quality=True)
    assert_image_result(result)
    assert result.resolved_method == method
    assert result.quality.computed
    assert result.quality.mean_delta_e < 1.5
    summary = result.to_dict()
    assert summary["quality"]["computed"] is True


def test_presets_and_config_serialization():
    presets = nv.list_presets()
    assert len(presets) == 12
    assert "auto" in presets and "flat_logo" in presets and "line_art" in presets

    for name in presets:
        cfg = nv.VectorizerConfig.from_preset(name)
        assert cfg == nv.VectorizerConfig.from_preset_name(name)
        roundtrip = nv.VectorizerConfig.from_dict(cfg.to_dict())
        assert roundtrip == cfg
        res = nv.vectorize(PNG_IMAGE, preset=name)
        assert (res.width, res.height) == (48, 32)
        assert ET.fromstring(res.svg).tag == f"{SVG_NS}svg"

    # Keyword constructor, string enum coercion, MappingProxyType, copy() without mutating base
    base = nv.VectorizerConfig(mode="illustration", method="Overlapping", max_colors=12)
    assert base.mode == nv.TraceMode.Illustration
    assert base.method == nv.TraceMethod.Overlapping
    assert base.max_colors == 12

    derived = base.copy(max_working_dim=1024, detect_shapes=True)
    assert base.max_working_dim == 0
    assert derived.max_working_dim == 1024
    assert derived.detect_shapes is True

    from_mapping = nv.VectorizerConfig.from_dict(
        MappingProxyType({"seam_strategy": "none", "max_threads": 2}),
        base="flat_logo",
    )
    assert from_mapping.detect_shapes is True
    assert from_mapping.seam_strategy == nv.SeamStrategy.None_
    assert from_mapping.max_threads == 2

    with pytest.raises(ValueError):
        nv.VectorizerConfig(nonexistent_field=1)
    with pytest.raises(ValueError):
        nv.VectorizerConfig(mode="not_a_mode")
    with pytest.raises(ValueError):
        nv.VectorizerConfig.from_preset("no_such_preset")
    with pytest.raises(ValueError):
        nv.vectorize(PNG_IMAGE, base, preset="flat_logo")


def test_color_order_rgb_default_and_bgr_parity():
    # Left half pure red RGB(220, 40, 30), right half pure blue RGB(30, 90, 210)
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[:, :16] = (220, 40, 30)
    rgb[:, 16:] = (30, 90, 210)
    bgr = rgb[:, :, ::-1].copy()

    res_rgb = nv.vectorize(rgb)
    res_bgr = nv.vectorize(bgr, color_order="bgr")
    assert res_rgb.svg == res_bgr.svg
    assert any(c.r > 200 and c.b < 60 for c in res_rgb.palette)
    assert any(c.b > 190 and c.r < 60 for c in res_rgb.palette)

    with pytest.raises(ValueError):
        nv.vectorize(rgb, color_order="hsv")


@pytest.mark.parametrize("channels", [1, 3, 4], ids=["gray", "rgb", "rgba"])
def test_array_inputs(channels):
    shape = (32, 48) if channels == 1 else (32, 48, channels)
    image = np.full(shape, 128, dtype=np.uint8)
    if channels == 4:
        image[:, :, 3] = 255
    assert_image_result(nv.vectorize(image, compute_quality=True))


@pytest.mark.parametrize("input_kind", ["bytes", "bytearray", "memoryview", "str_path", "pathlib"])
def test_encoded_inputs_and_save_path(input_kind, tmp_path):
    if input_kind == "bytes":
        src = PNG_IMAGE
    elif input_kind == "bytearray":
        src = bytearray(PNG_IMAGE)
    elif input_kind == "memoryview":
        src = memoryview(PNG_IMAGE)
    elif input_kind == "str_path":
        path = tmp_path / "input.png"
        path.write_bytes(PNG_IMAGE)
        src = str(path)
    else:
        path = tmp_path / "input.png"
        path.write_bytes(PNG_IMAGE)
        src = path

    res = nv.vectorize(src)
    assert_image_result(res)

    output = tmp_path / f"out_{input_kind}.svg"
    res.save(output)
    assert output.read_text(encoding="utf-8") == res.svg
    assert ET.parse(output).getroot().tag == f"{SVG_NS}svg"


def test_native_gif_decode():
    res = nv.vectorize(GIF_IMAGE, noise_min_area=0)
    assert (res.width, res.height) == (2, 2)
    assert any(c.r > 200 and c.b < 60 for c in res.palette)


def test_pil_image_and_multiformat_codec_smoke():
    pil_image = pytest.importorskip("PIL.Image")

    arr = np.zeros((32, 48, 3), dtype=np.uint8)
    arr[:, :24] = (230, 70, 50)
    arr[:, 24:] = (40, 120, 220)
    img_rgb = pil_image.fromarray(arr, mode="RGB")

    # Direct PIL.Image input must match RGB ndarray exactly (no channel swap)
    res_pil = nv.vectorize(img_rgb)
    res_arr = nv.vectorize(arr)
    assert res_pil.svg == res_arr.svg

    # Grayscale and paletted RGBA PIL images
    res_gray = nv.vectorize(img_rgb.convert("L"))
    assert (res_gray.width, res_gray.height) == (48, 32)
    img_p = img_rgb.convert("P", palette=pil_image.Palette.ADAPTIVE, colors=4)
    res_p = nv.vectorize(img_p)
    assert (res_p.width, res_p.height) == (48, 32)

    # Verify packaged C++ codecs decode PNG, JPEG, GIF, WebP, and TIFF in memory
    for fmt in ("PNG", "JPEG", "GIF", "WEBP", "TIFF"):
        buf = io.BytesIO()
        try:
            img_rgb.save(buf, format=fmt)
        except Exception:
            pytest.skip(f"Pillow built without {fmt} encoder")
        decoded = nv.vectorize(buf.getvalue())
        assert (decoded.width, decoded.height) == (48, 32), f"failed decoding {fmt}"
        assert decoded.num_shapes > 0


def test_save_missing_dir_error(tmp_path):
    result = nv.vectorize(PNG_IMAGE)
    with pytest.raises(OSError):
        result.save(tmp_path / "missing" / "output.svg")


@pytest.mark.parametrize(
    "image",
    [
        12345,
        np.zeros((32, 48, 3), dtype=np.float32),
        np.zeros((32,), dtype=np.uint8),
        np.zeros((32, 48, 2), dtype=np.uint8),
    ],
    ids=["unsupported-type", "float-array", "one-dimensional-array", "two-channel-array"],
)
def test_invalid_input(image):
    with pytest.raises((ValueError, TypeError)):
        nv.vectorize(image)


def test_unreadable_input(tmp_path):
    with pytest.raises((OSError, RuntimeError)):
        nv.vectorize(tmp_path / "missing.png")
    for data in (b"", b"invalid image"):
        with pytest.raises((ValueError, RuntimeError)):
            nv.vectorize(data)


@pytest.mark.parametrize(
    "rgb,expected_hex",
    [((0, 0, 0), "#000000"), ((255, 255, 255), "#ffffff"), ((17, 128, 231), "#1180e7")],
)
def test_rgb_value_type(rgb, expected_hex):
    c = nv.Rgb(*rgb)
    assert (c.r, c.g, c.b) == rgb
    assert c.to_tuple() == rgb
    assert c.hex == expected_hex
    assert c == nv.Rgb(*rgb)
    assert c != "not-an-rgb"


def test_uint16_and_noncontiguous_input():
    image = np.full((12, 16, 4), 32768, dtype=np.uint16)
    image[:, :, :3] = 65535
    result = nv.vectorize(image[::2, ::2], compute_quality=True)
    assert (result.width, result.height) == (8, 6)
    assert result.quality.max_alpha_error <= 2 / 255
    assert result.quality.mean_delta_e < 1.0


def test_transparent_hidden_color_invariance():
    a = np.zeros((12, 16, 4), dtype=np.uint8)
    b = a.copy()
    a[:, :, 0] = 255
    b[:, :, 1] = 255
    a[3:9, 4:12] = b[3:9, 4:12] = [255, 0, 0, 128]
    first = nv.vectorize(a, compute_quality=True)
    second = nv.vectorize(b, compute_quality=True)
    assert first.svg == second.svg
    assert first.quality.max_alpha_error <= 2 / 255


def test_empty_transparency():
    result = nv.vectorize(np.zeros((8, 8, 4), dtype=np.uint8), compute_quality=True)
    assert result.num_shapes == 0
    assert result.quality.max_delta_e < 1e-9
    assert ET.fromstring(result.svg).tag == f"{SVG_NS}svg"


def test_concurrent_vectorize_gil_release():
    def _worker(_: int) -> str:
        return nv.vectorize(PNG_IMAGE, max_threads=2).svg

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(_worker, range(4)))
    assert all(out == outputs[0] for out in outputs)


@pytest.mark.parametrize(
    "name,value",
    [("path_fidelity", float("nan")), ("max_colors", 1), ("noise_min_area", -1)],
)
def test_invalid_config(name, value):
    with pytest.raises(ValueError):
        nv.vectorize(PNG_IMAGE, **{name: value})
