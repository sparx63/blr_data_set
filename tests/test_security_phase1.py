"""Phase 1 security tests: headers, tight CORS, input sanitization, rate limits, REVIEW_TOKEN, and traversal matrix."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.server as srv


def _first_obs_id(client: TestClient) -> str:
    preds = client.get("/api/predictions?limit=1").json()["items"]
    assert preds
    return preds[0]["obs_id"]


def test_security_headers_api_root_docs_and_media() -> None:
    client = TestClient(srv.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    for hdr in (
        "strict-transport-security",
        "x-content-type-options",
        "x-frame-options",
        "referrer-policy",
        "permissions-policy",
        "cross-origin-resource-policy",
        "content-security-policy",
    ):
        assert hdr in r_root.headers
    assert r_root.headers["x-content-type-options"] == "nosniff"
    assert r_root.headers["x-frame-options"] == "DENY"
    assert r_root.headers["cross-origin-resource-policy"] == "same-origin"
    assert "script-src 'self';" in r_root.headers["content-security-policy"]
    assert "'unsafe-inline'" not in r_root.headers["content-security-policy"].split("style-src")[0]

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.headers["cross-origin-resource-policy"] == "cross-origin"

    r_docs = client.get("/docs")
    assert r_docs.status_code == 200
    assert "https://cdn.jsdelivr.net" in r_docs.headers["content-security-policy"]


def test_strict_cors_allowlist_and_project_preview_regex() -> None:
    client = TestClient(srv.app)

    ok_origins = [
        "https://beyond-the-canopy-frontend-roan.vercel.app",
        "https://beyond-the-canopy-frontend-git-main-team.vercel.app",
        "http://localhost:5173",
    ]
    for orig in ok_origins:
        r = client.get("/api/health", headers={"Origin": orig})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == orig

    bad_origins = [
        "https://evil.example.com",
        "https://unrelated-app.vercel.app",
    ]
    for orig in bad_origins:
        r = client.get("/api/health", headers={"Origin": orig})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") is None


def test_input_validation_extra_forbid_payload_cap_and_sanitization() -> None:
    srv.reset_rate_limits()
    client = TestClient(srv.app)
    obs_id = _first_obs_id(client)

    # extra="forbid" rejects unexpected fields on POST
    r_extra = client.post(
        "/api/speak",
        json={"obs_id": obs_id, "unexpected_admin_flag": True},
    )
    assert r_extra.status_code == 422

    r_bad_id = client.get("/api/predictions/not$valid!id")
    assert r_bad_id.status_code == 422

    r_pipe = client.post(
        "/api/pipeline/run",
        json={"config_path": "../secret.yaml"},
    )
    assert r_pipe.status_code == 422

    # Content-Length > 10 MB rejected cleanly with 413
    r_big = client.post(
        "/api/speak",
        content=b"{}",
        headers={"Content-Length": str(11 * 1024 * 1024), "Content-Type": "application/json"},
    )
    assert r_big.status_code == 413

    # Reviewer HTML/script tags stripped cleanly on review write (restoring review store afterwards)
    store_p = ROOT / "outputs" / "reviews_store.jsonl"
    had_store = store_p.exists()
    prior = store_p.read_bytes() if had_store else None
    try:
        r_rev = client.post(
            f"/api/observations/{obs_id}/review",
            json={
                "action": "mark_uncertain",
                "reviewer": "<b>FieldTech</b>",
                "reason": "<script>alert(1)</script>Low SNR call",
            },
        )
        assert r_rev.status_code == 200
        rec = r_rev.json()["action_record"]
        assert "<script>" not in rec["reason"] and "<b>" not in rec["reviewer"]
        assert rec["reviewer"] == "FieldTech"
    finally:
        srv.reset_rate_limits()
        if had_store and prior is not None:
            store_p.write_bytes(prior)
        elif store_p.exists():
            store_p.unlink()


def test_review_token_and_rate_limit_429_retry_after(monkeypatch) -> None:
    srv.reset_rate_limits()
    client = TestClient(srv.app)
    obs_id = _first_obs_id(client)

    # Optional REVIEW_TOKEN guard when set
    monkeypatch.setenv("REVIEW_TOKEN", "top-secret-review-token")
    r_unauth = client.post(
        f"/api/observations/{obs_id}/review",
        json={"action": "mark_uncertain", "reviewer": "tester"},
    )
    assert r_unauth.status_code == 401

    r_bad_tok = client.post(
        f"/api/observations/{obs_id}/review",
        json={"action": "mark_uncertain", "reviewer": "tester"},
        headers={"X-Review-Token": "wrong"},
    )
    assert r_bad_tok.status_code == 401

    # General POST rate limiter returns 429 + Retry-After
    monkeypatch.delenv("REVIEW_TOKEN", raising=False)
    monkeypatch.setattr(srv, "_POST_RATE_LIMIT_MAX", 2)
    try:
        for _ in range(2):
            assert client.post("/api/pipeline/run", json={}).status_code == 202
        limited = client.post("/api/pipeline/run", json={})
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1
    finally:
        srv.reset_rate_limits()


def test_media_traversal_matrix() -> None:
    client = TestClient(srv.app)
    attacks = [
        "/api/media/image/../.env",
        "/api/media/image/%2e%2e/.env",
        "/api/media/image/%252e%252e%252f.env",
        "/api/media/image/..%5c.env",
        "/api/media/image/test.jpg%00.png",
        "/api/media/image/.env",
        "/api/media/image/requirements.txt",
        "/media/audio/%2e%2e%2fconfigs%2fdefault.yaml",
    ]
    for url in attacks:
        r = client.get(url)
        assert r.status_code == 404, f"Expected 404 for traversal payload {url}, got {r.status_code}"
