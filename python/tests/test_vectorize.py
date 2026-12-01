"""Public Python API contract tests for the V3 vectorization engine."""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET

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
SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def config():
    cfg = nv.VectorizerConfig()
    cfg.compute_quality = True
    return cfg


def assert_image_result(result):
    assert (result.width, result.height) == (48, 32)
    assert result.num_shapes > 0
    assert result.palette
    root = ET.fromstring(result.svg_content)
    assert root.tag == f"{SVG_NS}svg"
    assert float(root.attrib["width"]) == 48
    assert float(root.attrib["height"]) == 32
    assert [float(value) for value in root.attrib["viewBox"].split()] == [0, 0, 48, 32]
    paths = root.findall(f".//{SVG_NS}path")
    rects = root.findall(f".//{SVG_NS}rect")
    circles = root.findall(f".//{SVG_NS}circle")
    assert paths or rects or circles
    assert all(path.attrib.get("d") for path in paths)


def test_default_vectorize():
    result = nv.vectorize(PNG_IMAGE)
    assert_image_result(result)
    assert len(result) == len(result.svg_content)
    assert not result.quality.computed


@pytest.mark.parametrize("method", [nv.TraceMethod.Abutting, nv.TraceMethod.Overlapping])
def test_methods_and_quality(method):
    cfg = nv.VectorizerConfig()
    cfg.method = method
    cfg.compute_quality = True
    result = nv.vectorize(PNG_IMAGE, cfg)
    assert_image_result(result)
    assert result.resolved_method == method
    assert result.quality.computed
    assert result.quality.mean_delta_e < 1.5


@pytest.mark.parametrize(
    "preset",
    [
        nv.TracePreset.Auto,
        nv.TracePreset.FlatLogo,
        nv.TracePreset.Illustration,
        nv.TracePreset.HighFidelityPhoto,
        nv.TracePreset.Colors3,
        nv.TracePreset.ShadesOfGray,
    ],
)
def test_presets(preset):
    cfg = nv.VectorizerConfig.from_preset(preset)
    result = nv.vectorize(PNG_IMAGE, cfg)
    assert (result.width, result.height) == (48, 32)
    assert ET.fromstring(result.svg_content).tag == f"{SVG_NS}svg"


def test_preset_by_name():
    cfg = nv.VectorizerConfig.from_preset_name("flat_logo")
    assert cfg.method == nv.TraceMethod.Overlapping
    assert cfg.detect_shapes is True
    with pytest.raises(ValueError):
        nv.VectorizerConfig.from_preset_name("no_such_preset")


@pytest.mark.parametrize("channels", [1, 3, 4], ids=["gray", "bgr", "bgra"])
def test_array_inputs(config, channels):
    shape = (32, 48) if channels == 1 else (32, 48, channels)
    image = np.full(shape, 128, dtype=np.uint8)
    if channels == 4:
        image[:, :, 3] = 255
    assert_image_result(nv.vectorize(image, config))


@pytest.mark.parametrize("input_kind", ["bytes", "file"])
def test_encoded_inputs(config, input_kind, tmp_path):
    image = PNG_IMAGE
    if input_kind == "file":
        path = tmp_path / "input.png"
        path.write_bytes(PNG_IMAGE)
        image = str(path)
    assert_image_result(nv.vectorize(image, config))


def test_save_svg(config, tmp_path):
    result = nv.vectorize(PNG_IMAGE, config)
    output = tmp_path / "output.svg"
    result.save(str(output))
    assert output.read_text(encoding="utf-8") == result.svg_content
    assert ET.parse(output).getroot().tag == f"{SVG_NS}svg"
    with pytest.raises(OSError):
        result.save(str(tmp_path / "missing" / "output.svg"))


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
        nv.vectorize(str(tmp_path / "missing.png"))
    for data in (b"", b"invalid image"):
        with pytest.raises((ValueError, RuntimeError)):
            nv.vectorize(data)


@pytest.mark.parametrize("rgb", [(0, 0, 0), (255, 255, 255), (17, 128, 231)])
def test_rgb_roundtrip(rgb):
    assert nv.Rgb.from_rgb255(*rgb).to_rgb255() == rgb


def test_uint16_and_noncontiguous_input():
    image = np.full((12, 16, 4), 32768, dtype=np.uint16)
    image[:, :, :3] = 65535
    cfg = nv.VectorizerConfig()
    cfg.compute_quality = True
    result = nv.vectorize(image[::2, ::2], cfg)
    assert (result.width, result.height) == (8, 6)
    assert result.quality.max_alpha_error <= 2 / 255
    assert result.quality.mean_delta_e < 1.0


def test_transparent_hidden_color_invariance():
    a = np.zeros((12, 16, 4), dtype=np.uint8)
    b = a.copy()
    a[:, :, 0] = 255
    b[:, :, 1] = 255
    a[3:9, 4:12] = b[3:9, 4:12] = [0, 0, 255, 128]
    cfg = nv.VectorizerConfig()
    cfg.compute_quality = True
    first, second = nv.vectorize(a, cfg), nv.vectorize(b, cfg)
    assert first.svg_content == second.svg_content
    assert first.quality.max_alpha_error <= 2 / 255


def test_empty_transparency():
    cfg = nv.VectorizerConfig()
    cfg.compute_quality = True
    result = nv.vectorize(np.zeros((8, 8, 4), dtype=np.uint8), cfg)
    assert result.num_shapes == 0
    assert result.quality.max_delta_e == 0.0
    assert ET.fromstring(result.svg_content).tag == f"{SVG_NS}svg"


@pytest.mark.parametrize(
    "name,value",
    [("path_fidelity", float("nan")), ("max_colors", 1), ("noise_min_area", -1)],
)
def test_invalid_config(name, value):
    config = nv.VectorizerConfig()
    setattr(config, name, value)
    with pytest.raises(ValueError):
        nv.vectorize(PNG_IMAGE, config)
