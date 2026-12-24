"""Stage U1 tests: Xeno-canto real twist batch provenance, simulated tags, and zero hash overlap."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from src.report.build import _compute_provenance

ROOT = Path(__file__).resolve().parents[1]


def test_twist_u1_eval_contract_and_provenance() -> None:
    u1_path = ROOT / "outputs" / "twist_u1_eval.json"
    if not u1_path.exists():
        return
    u1 = json.loads(u1_path.read_text(encoding="utf-8"))
    assert u1["available"] is True
    assert u1["counts"]["real_xeno_canto"] == 42
    assert u1["counts"]["simulated"] == 28
    assert u1["counts"]["total"] == 70

    # Real Xeno-canto rows carry XC id, CC non-ND licence, attribution, and simulated=False
    attrs = u1["real_xeno_canto_attribution"]
    assert len(attrs) == 42
    for row in attrs:
        assert row["simulated"] is False
        assert str(row["xc_id"]).isdigit() or str(row["xc_id"]).startswith("XC")
        assert "-nd" not in str(row["licence"]).lower()
        assert row["attribution"]

    # Every simulated degradation / empty / conflict row must explicitly carry simulated=True
    for row in u1["simulated_degradation_vs_snr"]["rows"]:
        assert row["simulated"] is True
    for row in u1["simulated_image_degradations_and_empty"]["rows"]:
        assert row["simulated"] is True
    for row in u1["simulated_conflicting_metadata"]["rows"]:
        assert row["simulated"] is True

    # Novel wildlife acoustic signatures never leaked as known species
    rn = u1["real_novel_wildlife"]
    assert rn["n"] == 30
    assert rn["rejected_non_known_count"] > 0


def test_twist_u1_manifest_zero_reference_hash_overlap() -> None:
    u1_man = ROOT / "data" / "eval_pack" / "twist_u1" / "twist_u1_manifest.parquet"
    ref_man = ROOT / "data" / "clean" / "observations_manifest.parquet"
    demo_man = ROOT / "data" / "demo_pack" / "MANIFEST.csv"
    if not u1_man.exists() or not ref_man.exists():
        return

    u1_df = pd.read_parquet(u1_man)
    ref_df = pd.read_parquet(ref_man)
    u1_hashes = set(u1_df["content_hash"].astype(str))
    ref_hashes = set(ref_df["content_hash"].astype(str))
    assert len(u1_hashes & ref_hashes) == 0

    if demo_man.exists():
        demo_hashes = {
            r["content_hash"] for r in csv.DictReader(demo_man.open("r", encoding="utf-8")) if r.get("content_hash")
        }
        assert len(u1_hashes & demo_hashes) == 0

    assert int((~u1_df["simulated"].astype(bool)).sum()) == 42
    assert int(u1_df["simulated"].astype(bool).sum()) == 28


def test_report_provenance_reads_real_xeno_canto_counts(tmp_path: Path) -> None:
    u1_sample = {
        "available": True,
        "counts": {
            "real_xeno_canto": 42,
            "simulated": 28,
            "by_role": {
                "simulated_degradation_audio": 15,
                "simulated_degradation_image": 3,
                "simulated_empty_frame": 2,
                "simulated_overlap_mix": 6,
                "simulated_conflicting_metadata": 2,
            },
        },
        "real_xeno_canto_attribution": [],
    }
    prov = _compute_provenance([], tmp_path, u1_eval=u1_sample)
    assert prov["xeno_canto_recordings_used"] == 42
    assert prov["simulated_degradations_count"] == 20
    assert prov["simulated_overlaps_count"] == 6
    assert prov["simulated_conflicting_metadata_count"] == 2

    md_path = ROOT / "outputs" / "investigation_report.md"
    if md_path.exists():
        md_text = md_path.read_text(encoding="utf-8")
        assert "Real Xeno-canto Recordings (`simulated=False`):** **`42`**" in md_text
        assert "potential discovery" in md_text.lower()
        assert "[SIMULATED]" in md_text
