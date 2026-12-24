"""Stage U6 tests: Real Xeno-canto multi-family wildlife open-set benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.server import app

ROOT = Path(__file__).resolve().parents[1]


def test_xc_openset_eval_structure_cis_and_disclosure() -> None:
    p = ROOT / "outputs" / "xc_openset_eval.json"
    if not p.exists():
        return
    js = json.loads(p.read_text(encoding="utf-8"))
    assert js["available"] is True
    assert js["n_held_out_sets"] >= 3
    assert "pretrained" in js["pretrained_encoder_disclosure"].lower()
    assert len(js["species_counts"]) >= 5

    sm = js["summary"]
    assert sm["auroc"] is not None
    assert sm["unknown_detection_at_90_known_recall"] is not None
    assert sm["known_false_rejection_rate"] is not None

    for r in js["runs"]:
        ss = r["sample_sizes"]
        assert ss["n_train"] > 0 and ss["n_calib"] > 0
        assert ss["n_test_known"] > 0 and ss["n_test_unknown"] > 0
        assert r["auroc_ci95"] is not None
        assert r["aupr_ci95"] is not None
        assert r["unknown_detection_ci95"] is not None
        assert r["known_false_rejection_ci95"] is not None
        assert not (set(r["known_species"]) & set(r["withheld_species"]))

    client = TestClient(app)
    resp = client.get("/api/xc-openset")
    assert resp.status_code == 200
    assert resp.json()["n_held_out_sets"] >= 3
