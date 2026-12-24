#!/usr/bin/env python3
"""Smoke test script hitting every Beyond the Canopy v2 API endpoint against a live URL."""

from __future__ import annotations

import argparse
import json
from typing import Any

import requests


def smoke_test(base_url: str, timeout: float = 15.0) -> dict[str, Any]:
    url = base_url.rstrip("/")
    results: dict[str, Any] = {"base_url": url, "checks": {}}

    def _get(path: str, expect_json: bool = True) -> Any:
        r = requests.get(f"{url}{path}", timeout=timeout)
        assert r.status_code == 200, f"GET {path} returned {r.status_code}: {r.text[:200]}"
        return r.json() if expect_json else r

    # 1. Health & run status
    health = _get("/api/health")
    assert health["status"] == "ok", f"Unexpected health: {health}"
    results["checks"]["health"] = {"mock_mode": health["mock_mode"], "record_count": health["record_count"]}

    run_st = _get("/api/run/status")
    assert "status" in run_st and "stage" in run_st
    results["checks"]["run_status"] = run_st["status"]

    # 2. Predictions page & single detail
    preds_page = _get("/api/predictions?limit=10")
    assert preds_page["total"] > 0 and len(preds_page["items"]) > 0
    first_obs = preds_page["items"][0]["obs_id"]
    detail = _get(f"/api/predictions/{first_obs}")
    assert detail["obs_id"] == first_obs
    results["checks"]["predictions"] = {"total": preds_page["total"], "sample_obs": first_obs}

    # 3. Metrics, unknown-proof, clusters, umap, audit, habitat
    metrics = _get("/api/metrics")
    assert "state_counts" in metrics and metrics["n_records"] > 0
    results["checks"]["metrics"] = {"n_records": metrics["n_records"], "openset_auroc": metrics.get("openset_auroc")}

    proof = _get("/api/unknown-proof")
    results["checks"]["unknown_proof"] = "available" if "runs" in proof else proof.get("available")

    ba = _get("/api/before-after")
    results["checks"]["before_after"] = ba.get("run_id") if "run_id" in ba else ba.get("available")

    u1 = _get("/api/twist-u1")
    results["checks"]["twist_u1_real_xc"] = (u1.get("counts") or {}).get("real_xeno_canto")

    xc = _get("/api/xc-openset")
    results["checks"]["xc_openset_sets"] = xc.get("n_held_out_sets", 0)

    gs = _get("/api/ghost/summary")
    results["checks"]["ghost_cal_brier"] = ((gs.get("cal_validation") or {}).get("bayesian_oof_cv") or {}).get(
        "brier_score"
    )
    results["checks"]["ghost_blind_cost"] = (gs.get("blind_results") or {}).get("selected_total_cost")
    _ = _get("/api/ghost/audit")
    _ = _get("/api/ghost/cal-validation")
    _ = _get("/api/ghost/detection-model")
    _ = _get("/api/ghost/sites?limit=5")
    _ = _get("/api/ghost/trends?limit=5")
    _ = _get("/api/ghost/optimizer")

    evs = _get("/api/events")
    results["checks"]["events_detected"] = evs.get("total_events_detected")

    rq = _get("/api/review/queue?limit=5")
    results["checks"]["review_queue_total"] = rq.get("total_candidates")

    hist = _get(f"/api/observations/{first_obs}/history")
    assert hist["ai_output_mutated"] is False
    results["checks"]["history_audit_entries"] = len(hist.get("audit_trail") or [])

    rexp = requests.get(f"{url}/api/reviews/export?format=json", timeout=timeout)
    assert rexp.status_code == 200
    results["checks"]["reviews_export"] = rexp.json().get("count", 0)

    rep = _get("/api/report")
    results["checks"]["report"] = rep.get("available")

    adapt = _get("/api/adaption")
    results["checks"]["adaption_log_count"] = adapt.get("usage_log_count", 0)

    clusters = _get("/api/clusters")
    assert "clusters" in clusters and "associations" in clusters
    results["checks"]["clusters"] = len(clusters["clusters"])

    umap_aud = _get("/api/umap?modality_space=audio")
    umap_img = _get("/api/umap?modality_space=image")
    assert isinstance(umap_aud, list) and isinstance(umap_img, list)
    results["checks"]["umap"] = {"audio": len(umap_aud), "image": len(umap_img)}

    audit = _get("/api/audit")
    assert "rows" in audit
    hab = _get("/api/habitat/sites")
    assert hab["can_detect_animals"] is False and len(hab["sites"]) > 0
    results["checks"]["habitat_sites"] = len(hab["sites"])

    # 4. What-if & Speak
    pair_item = next(
        (x for x in _get("/api/predictions?modality=both&limit=10")["items"]),
        preds_page["items"][0],
    )
    wi = _get(f"/api/whatif/{pair_item['obs_id']}?drop=audio")
    assert wi["obs_id"] == pair_item["obs_id"]

    sp_resp = requests.post(f"{url}/api/speak", json={"obs_id": first_obs}, timeout=timeout)
    assert sp_resp.status_code == 200
    assert sp_resp.json()["mode"] in {"browser", "elevenlabs"}

    # 5. Live analyze (either analyzed OR clean "not available in this deployment" flag)
    an_resp = requests.post(
        f"{url}/api/analyze",
        files={"file": ("probe.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        timeout=timeout,
    )
    assert an_resp.status_code == 200, f"POST /api/analyze returned {an_resp.status_code}: {an_resp.text[:200]}"
    an_js = an_resp.json()
    assert "available" in an_js
    results["checks"]["analyze"] = an_js.get("status")

    # 6. Curated Media Bundle attribution + bundled asset + unbundled graceful flag
    attr = _get("/api/media/attribution")
    results["checks"]["media_attribution_files"] = attr.get("count", 0)
    if attr.get("items"):
        sample_row = attr["items"][0]
        kind = sample_row["media_kind"]
        bpath = sample_row["bundle_path"]
        fname = bpath.split("/", 1)[-1]
        mr = requests.get(f"{url}/api/media/{kind}/{fname}", timeout=timeout)
        assert mr.status_code == 200 and len(mr.content) > 50, f"Bundled media failed: {kind}/{fname}"
        results["checks"]["sample_bundled_media"] = f"/api/media/{kind}/{fname}"

    miss_mr = _get("/api/media/audio/NON_EXISTENT_UNBUNDLED_999.ogg")
    assert miss_mr.get("media_included") is False and "not included" in miss_mr.get("status", "").lower()
    results["checks"]["unbundled_media_graceful"] = miss_mr.get("status")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test deployed Beyond the Canopy v2 API")
    parser.add_argument("--url", default="http://127.0.0.1:7860", help="Base URL of running server")
    args = parser.parse_args()
    res = smoke_test(args.url)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
