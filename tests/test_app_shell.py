"""The single app in src/api/main.py: frontend serving, security headers, compression."""
import gzip
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import main


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)   # no `with`: the lifespan (model warm-up) does not run


def test_frontend_is_served_with_revalidation_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache" and r.headers["etag"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "camera=(self)" in r.headers["permissions-policy"]
    assert client.get("/", headers={"If-None-Match": r.headers["etag"]}).status_code == 304


def test_header_csp_matches_the_meta_tag_and_limits_embedding(client):
    html = (main.FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    meta = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html).group(1)
    assert meta == main.CSP
    for path in ("/", "/js/face-worker.js", "/api/v1/health", "/no-such-file"):
        assert client.get(path).headers["content-security-policy"] == \
            f"{main.CSP}; frame-ancestors 'self' https://huggingface.co https://*.streamlit.app"
    docs = client.get("/docs")
    assert docs.status_code == 200 and "'unsafe-inline'" in docs.headers["content-security-policy"]
    assert "'unsafe-inline'" not in main.CSP and "'unsafe-eval'" not in main.CSP


def test_api_responses_are_never_cached_and_api_routes_win_over_static(client):
    for path in ("/health", "/api/v1/health", "/openapi.json", "/no-such-file"):
        assert client.get(path).headers["cache-control"] == "no-store", path
    assert client.get("/health").json() == {"status": "ok", "service": "trifusion", "version": "1.0.0"}
    assert client.get("/api/v1/health").json()["status"] == "ok"
    assert set(client.get("/api/v1/health").json()["models"]) >= {"vision", "audio", "text", "agent"}


def test_text_assets_are_gzipped_and_dense_binaries_are_not(client):
    js = client.get("/vendor/mediapipe/vision_bundle.mjs")
    assert js.headers["content-encoding"] == "gzip" and "javascript" in js.headers["content-type"]
    onnx = client.get("/models/face_emotion.onnx", headers={"Range": "bytes=0-99"})
    assert onnx.status_code == 206 and "content-encoding" not in onnx.headers and len(onnx.content) == 100


@pytest.mark.parametrize("path", ["/../.env", "/%2e%2e/.env", "/..%2f.env", "/js/%00.wasm", "/.env", "/src/api/main.py"])
def test_nothing_outside_the_frontend_folder_is_reachable(client, path):
    assert client.get(path).status_code == 404


def test_prebuilt_gz_is_used_for_wasm_only_when_the_client_accepts_gzip(tmp_path):
    body = b"\0asm" + bytes(5000)
    (tmp_path / "a.wasm").write_bytes(body)
    (tmp_path / "a.wasm.gz").write_bytes(gzip.compress(body))
    (tmp_path / "b.wasm").write_bytes(body)                     # no .gz sibling
    (tmp_path / "c.js").write_text("x")
    (tmp_path / "c.js.gz").write_bytes(gzip.compress(b"stale"))  # only wasm is pinned by a hash
    app = FastAPI()
    app.mount("/", main.Frontend(directory=tmp_path, html=True))
    c = TestClient(app)

    packed = c.get("/a.wasm")
    assert packed.content == body and packed.headers["content-encoding"] == "gzip"
    assert packed.headers["content-type"] == "application/wasm" and "Accept-Encoding" in packed.headers["vary"]
    assert int(packed.headers["content-length"]) < 200

    plain = c.get("/a.wasm", headers={"Accept-Encoding": "identity"})
    assert plain.content == body and "content-encoding" not in plain.headers
    assert c.get("/b.wasm").content == body and "content-encoding" not in c.get("/b.wasm").headers
    assert c.get("/c.js").text == "x"
    assert c.post("/a.wasm").status_code == 405
