"""Public input/output contracts; image quality is checked separately during algorithm work."""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import neroued_vectorizer as nv


# A 48 x 32 opaque PNG with two vertical gray regions. No image codec is needed
# in the test environment, so file and bytes tests also run against wheels.
PNG_IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAADAAAAAgCAIAAADbtmxLAAAAqElEQVRYCa3BAQEAAAiDMCxC/yjEssS3U1moWDiV"
    "hYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqF"
    "U1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1moWDiVhYqFU1mo"
    "WDiVhYqFB7fPVmE9YJADAAAAAElFTkSuQmCC"
)
SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture(params=[nv.PipelineMode.V1, nv.PipelineMode.V2], ids=["v1", "v2"])
def config(request):
    config = nv.VectorizerConfig()
    config.pipeline_mode = request.param
    return config


def assert_image_result(result):
    assert (result.width, result.height) == (48, 32)
    assert result.num_shapes > 0
    assert result.palette
    root = ET.fromstring(result.svg_content)
    assert root.tag == f"{SVG_NS}svg"
    assert float(root.attrib["width"]) == 48
    assert float(root.attrib["height"]) == 32
    assert [float(value) for value in root.attrib["viewBox"].split()] == [0, 0, 48, 32]
    paths = root.findall(f"{SVG_NS}path")
    assert paths
    assert all(path.attrib.get("d") for path in paths)


def test_default_vectorize():
    result = nv.vectorize(PNG_IMAGE)
    assert_image_result(result)
    assert len(result) == len(result.svg_content)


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
        with pytest.raises(RuntimeError):
            nv.vectorize(data)


@pytest.mark.parametrize("rgb", [(0, 0, 0), (255, 255, 255), (17, 128, 231)])
def test_rgb_roundtrip(rgb):
    assert nv.Rgb.from_rgb255(*rgb).to_rgb255() == rgb
