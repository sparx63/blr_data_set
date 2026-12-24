#!/usr/bin/env python3
"""Verify that key numbers and wording in README, WRITEUP, PORTAL_SUBMISSION, and frontend match outputs/*.json."""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(rel: str) -> dict | list:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def main() -> int:
    preds = _load("outputs/predictions.json")
    metrics = _load("outputs/metrics.json")
    ba = _load("outputs/before_after.json")
    proof = _load("outputs/unknown_proof.json")
    xc = _load("outputs/xc_openset_eval.json")
    twist = _load("outputs/twist_u1_eval.json")
    ghost_sum = _load("outputs/ghost/summary.json")
    ghost_cal = _load("outputs/ghost/cal_validation.json")
    ghost_opt = _load("outputs/ghost/optimizer.json")
    adaption_q = _load("outputs/adaption_quality.json")

    assert isinstance(preds, list) and len(preds) == 543, f"Expected 543 predictions, got {len(preds)}"
    assert metrics["manifest_rows"] == 548

    expected_fragments = {
        "n_predictions": "543",
        "strict_acc": f"{ba['old_test_known']['before']['accuracy']:.4f}",  # 0.6279
        "cand_acc": f"{ba['accuracy_reconciliation']['secondary_candidate_including_ambiguous']['accuracy']:.4f}",  # 0.7674
        "ungated_acc": f"{ba['accuracy_reconciliation']['secondary_ungated_closed_set']['accuracy']:.4f}",  # 0.8605
        "audio_proof_auroc": f"{proof['summary']['audio_camera_free_proxy']['auroc_fused']['mean']:.4f}",  # 0.9645
        "vision_proof_auroc": f"{proof['summary']['vision_camera_trap_only']['auroc_fused']['mean']:.4f}",  # 0.8379
        "xc_mean_auroc": f"{xc['summary']['auroc']['mean']:.4f}",  # 0.6777
        "twist_real_xc": str(twist["counts"]["real_xeno_canto"]),  # 42
        "ghost_cal_brier": f"{ghost_cal['bayesian_oof_cv']['brier_score']:.5f}",  # 0.09029
        "ghost_naive_brier": f"{ghost_cal['naive_raw_detection_baseline']['brier_score']:.5f}",  # 0.29202
        "ghost_cal_auroc": f"{ghost_cal['bayesian_oof_cv']['auroc']:.5f}",  # 0.94607
        "ghost_milp_cost": str(ghost_opt["total_cost"]),  # 30
        "ghost_milp_sites": str(ghost_opt["selected_count"]),  # 20
        "ghost_central": str(ghost_opt["region_counts"]["CENTRAL"]),  # 6
        "ghost_north": str(ghost_opt["region_counts"]["NORTH"]),  # 9
        "ghost_south": str(ghost_opt["region_counts"]["SOUTH"]),  # 5
        "adaption_ds": adaption_q["dataset_id"],
    }

    doc_targets = [
        ROOT / "README.md",
        ROOT / "docs" / "WRITEUP.md",
        ROOT / "docs" / "PORTAL_SUBMISSION.md",
    ]

    failures: list[str] = []

    for doc in doc_targets:
        txt = doc.read_text(encoding="utf-8")
        # 1. Check real output values appear faithfully in docs
        for key, token in expected_fragments.items():
            if doc.name == "PORTAL_SUBMISSION.md" and key in {"ghost_milp_sites", "ghost_central"}:
                pass
            if token not in txt:
                # Allow 3-decimal rounding in README/PORTAL if 4-decimal exact is present in WRITEUP
                if key in {"audio_proof_auroc", "vision_proof_auroc", "ghost_cal_auroc"} and token[:5] in txt:
                    continue
                failures.append(f"{doc.relative_to(ROOT)}: missing verified metric {key}={token}")

        # 2. Check no forbidden leftover claims or uncontextualized accuracy
        for ln_no, line in enumerate(txt.splitlines(), 1):
            if "0.911" in line:
                failures.append(f"{doc.relative_to(ROOT)}:{ln_no}: leftover 0.911 reference")
            if re.search(r"new species", line, re.IGNORECASE):
                low = line.lower()
                if not any(
                    neg in low
                    for neg in ("never confirmed new species", "not confirmed new species", 'never "new species"')
                ):
                    failures.append(
                        f"{doc.relative_to(ROOT)}:{ln_no}: unsafe 'new species' wording: {line.strip()[:80]}"
                    )
            if re.search(r"\baccuracy\b", line, re.IGNORECASE):
                low = line.lower()
                if not any(
                    tag in low
                    for tag in (
                        "strict",
                        "candidate",
                        "ungated",
                        "closed-set",
                        "forced-guess",
                        "trend",
                        "calibration",
                        "dropout",
                        "signature",
                        "unconfirmed",
                    )
                ):
                    failures.append(
                        f"{doc.relative_to(ROOT)}:{ln_no}: unqualified accuracy mention: {line.strip()[:90]}"
                    )

    # 3. Check frontend source UI text for forbidden wording
    for tsx in sorted((ROOT / "frontend" / "src").rglob("*.ts*")):
        if tsx.name.endswith(".test.ts") or tsx.name.endswith(".test.tsx"):
            continue
        txt = tsx.read_text(encoding="utf-8", errors="ignore")
        for ln_no, line in enumerate(txt.splitlines(), 1):
            if "0.911" in line:
                failures.append(f"{tsx.relative_to(ROOT)}:{ln_no}: leftover 0.911 in UI")
            if re.search(r"new species", line, re.IGNORECASE):
                failures.append(f"{tsx.relative_to(ROOT)}:{ln_no}: unsafe 'new species' in UI")

    summary = {
        "checked_docs": [str(p.relative_to(ROOT)) for p in doc_targets],
        "expected_fragments": expected_fragments,
        "ghost_blind_selected_cost": ghost_sum["blind_results"]["selected_total_cost"],
        "failures_count": len(failures),
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
