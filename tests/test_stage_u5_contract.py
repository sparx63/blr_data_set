"""Stage U5 tests: OpenAPI schema sync, CORS allowlist (Vite/Next/Vercel), and handoff docs."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.server import app

ROOT = Path(__file__).resolve().parents[1]


def test_openapi_json_is_committed_and_in_sync_with_live_routes() -> None:
    oa_path = ROOT / "docs" / "openapi.json"
    assert oa_path.exists(), "docs/openapi.json missing; run python -m scripts.export_openapi"
    saved = json.loads(oa_path.read_text(encoding="utf-8"))
    live = app.openapi()

    assert set(saved["paths"].keys()) == set(live["paths"].keys())
    for required_path in (
        "/api/health",
        "/api/predictions",
        "/api/clusters",
        "/api/registry",
        "/api/events",
        "/api/report",
        "/api/before-after",
        "/api/adaption",
        "/api/unknown-proof",
        "/api/twist-u1",
        "/api/observations/{obs_id}/history",
        "/api/observations/{obs_id}/review",
        "/api/review/queue",
        "/api/reviews/export",
        "/api/media/status/{obs_id}",
    ):
        assert required_path in live["paths"]


def test_cors_allows_vite_next_and_vercel_previews() -> None:
    client = TestClient(app)
    for origin in (
        "http://localhost:5173",
        "http://localhost:3000",
        "https://beyond-the-canopy-ui.vercel.app",
    ):
        resp = client.options(
            "/api/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code in (200, 204)
        assert resp.headers.get("access-control-allow-origin") == origin


def test_contract_and_handoff_docs_cover_required_screens_and_rules() -> None:
    contract = (ROOT / "docs" / "API_CONTRACT.md").read_text(encoding="utf-8")
    handoff = (ROOT / "docs" / "FRONTEND_HANDOFF.md").read_text(encoding="utf-8")

    assert "## 6. CHANGELOG" in contract
    assert "/api/events" in contract
    assert "/api/review/queue" in contract

    for screen_name in (
        "Overview",
        "Recognition",
        "Acoustic Lab",
        "Camera Traps",
        "Discovery",
        "Unknown Registry",
        "Adaptation (Before / After)",
        "Ecology",
        "Investigation Queue",
        "Report",
    ):
        assert screen_name in handoff, f"Missing screen mapping in FRONTEND_HANDOFF.md: {screen_name}"

    assert "media not included" in handoff
    assert "30–60 s" in handoff or "30-60" in handoff
    assert "VITE_API_BASE_URL" in handoff
