"""End-to-end API tests for the interactive Web Studio (web/app.py)."""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("cv2")
from fastapi.testclient import TestClient  # noqa: E402
import cv2  # noqa: E402


def _load_studio_app():
    app_path = Path(__file__).resolve().parents[2] / "web" / "app.py"
    if not app_path.exists():
        pytest.skip("web/app.py not present (wheel-only environment)")
    spec = importlib.util.spec_from_file_location("nv_web_studio", app_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


@pytest.fixture(scope="module")
def client():
    return TestClient(_load_studio_app())


def test_static_assets_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "neroued_vectorizer" in r.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_presets_and_samples(client):
    presets = client.get("/api/presets").json()
    assert len(presets["presets"]) == 12
    assert set(presets["enums"]["methods"]) == {"Auto", "Abutting", "Overlapping"}

    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) >= 4
    for s in samples:
        meta = client.post(f"/api/samples/{s['id']}").json()
        assert meta["image_id"]
        assert meta["width"] > 0 and meta["height"] > 0
        assert meta["preview_url"].startswith("data:image/png;base64,")


def test_upload_raw_and_json_and_vectorize_both_methods(client):
    img = np.full((64, 80, 4), (240, 240, 240, 255), dtype=np.uint8)
    cv2.circle(img, (40, 32), 20, (30, 80, 220, 255), -1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    # Raw binary upload
    up = client.post(
        "/api/upload",
        content=buf.tobytes(),
        headers={"Content-Type": "application/octet-stream", "X-Filename": "dot.png"},
    )
    assert up.status_code == 200
    meta = up.json()
    assert (meta["width"], meta["height"]) == (80, 64)

    # JSON base64 upload gives identical image_id
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    up2 = client.post("/api/upload", json={"image_b64": b64, "filename": "dot.png"})
    assert up2.status_code == 200
    assert up2.json()["image_id"] == meta["image_id"]

    # Vectorize in both Abutting and Overlapping modes
    for method in ("Abutting", "Overlapping"):
        res = client.post(
            "/api/vectorize",
            json={
                "image_id": meta["image_id"],
                "config": {"method": method, "detect_shapes": True, "compute_quality": True},
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["svg"].startswith("<svg")
        assert data["stats"]["resolved_method"] == method
        assert data["stats"]["num_shapes"] >= 1
        assert data["quality"]["computed"] is True
        assert data["quality"]["mean_delta_e"] < 1.5


def test_invalid_upload_and_missing_id(client):
    assert client.post("/api/upload", content=b"not an image").status_code == 400
    assert client.post("/api/vectorize", json={"image_id": "nonexistent"}).status_code == 404
    assert client.post("/api/samples/no_such_sample").status_code == 404
