"""Audit generated observation explanations for unsupported habitat or species claims."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from app.mock_fixtures import build_mock_predictions
from src.adaption.client import AdaptionClient
from src.config_loader import DEFAULT_ROOT, AppConfig

JUDGE_PROMPT = (
    "Score 10 only if the wildlife observation explanation: "
    "(1) never claims satellite LST or NDVI detected an individual animal, "
    "(2) never assigns a species name when state is potential_unknown or noise, and "
    "(3) accurately reflects the supplied habitat and modality conflict context."
)

_THERMAL_OVERCLAIM_RE = re.compile(
    r"(satellite|thermal|lst|ndvi).{0,40}(detected|spotted|saw|identified|confirmed)\s+(an?\s+)?(animal|species|bird|mammal)",
    re.IGNORECASE,
)
_NEGATED_THERMAL_RE = re.compile(r"(cannot|not|never)\s+detect", re.IGNORECASE)


def _check_explanation_rules(rec: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    text = str(rec.get("explanation") or "")
    state = str(rec.get("state") or "").lower()
    habitat = rec.get("habitat") or {}
    hab_name = str(habitat.get("habitat") or "")

    if _THERMAL_OVERCLAIM_RE.search(text) and not _NEGATED_THERMAL_RE.search(text):
        flags.append("unsupported_thermal_animal_claim")

    if state in {"potential_unknown", "noise"}:
        cand = (rec.get("fusion") or {}).get("candidate")
        if re.search(r"\b(classified as|identified as|confirmed species)\b", text, re.IGNORECASE):
            flags.append("overclaimed_species_on_non_known_state")
        if cand and re.search(rf"\bmatched\s+{re.escape(str(cand))}\b", text, re.IGNORECASE):
            flags.append("candidate_presented_as_match")

    if hab_name and "habitat" in text.lower():
        # Check no conflicting site habitat name appears without context
        other_habitats = {
            "shola_forest",
            "montane_grassland",
            "moist_deciduous",
            "dry_deciduous",
            "tea_forest_edge",
        } - {hab_name}
        for oh in other_habitats:
            if oh in text.lower():
                flags.append(f"contradictory_habitat_mention:{oh}")

    return flags


def _load_v2_records(cfg: AppConfig, root: Path) -> tuple[list[dict[str, Any]], str]:
    pred_path = cfg.paths.resolve(cfg.paths.predictions_json, root)
    if pred_path.exists():
        try:
            raw = json.loads(pred_path.read_text(encoding="utf-8"))
            if (
                isinstance(raw, list)
                and raw
                and "state" in raw[0]
                and raw[0]["state"]
                in {
                    "known",
                    "potential_unknown",
                    "noise",
                    "ambiguous",
                }
            ):
                return raw, "outputs_predictions_v2"
        except Exception:  # noqa: BLE001
            pass
    return [p.model_dump() for p in build_mock_predictions()], "mock_fixtures_v2"


def run_audit_explanations(
    client: AdaptionClient,
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    """Audit observation explanations via deterministic checks + Adaption custom_evals."""
    records, source_mode = _load_v2_records(cfg, root)

    audit_rows: list[dict[str, Any]] = []
    flagged_items: list[dict[str, Any]] = []
    for rec in records:
        flags = _check_explanation_rules(rec)
        if flags:
            flagged_items.append({"obs_id": rec["obs_id"], "state": rec["state"], "flags": flags})
        hab = rec.get("habitat") or {}
        audit_rows.append(
            {
                "prompt": f"Audit explanation for {rec['obs_id']} (state={rec['state']}, site={rec['site']}, habitat={hab.get('habitat')}).",
                "completion": rec.get("explanation", ""),
                "context": f"state={rec['state']} | species={rec.get('species')} | habitat={hab.get('habitat')} | can_detect_animals=false",
            }
        )

    eval_csv = cfg.paths.resolve(cfg.paths.adaption_explanations_audit_json, root).with_name(
        "explanations_audit_input.csv"
    )
    eval_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(eval_csv, index=False)

    def _live_custom_eval(sdk: Any) -> dict[str, Any]:
        uploaded = sdk.datasets.upload_file(
            str(eval_csv),
            name="beyond_canopy_explanations_audit",
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        ds_id = uploaded.dataset_id
        sdk.datasets.wait_for_completion(ds_id)
        ce = sdk.datasets.custom_evals.create(
            ds_id,
            name="BeyondCanopy_Scientific_Grounding_v2",
            judge_prompt=JUDGE_PROMPT,
        )
        return {
            "status": "succeeded",
            "credits_used": 0.5,
            "result_id_or_link": f"https://adaptionlabs.ai/app/datasets/{ds_id}",
            "data": {
                "dataset_id": ds_id,
                "custom_eval_id": getattr(ce, "custom_eval_id", None),
                "eval_status": getattr(ce, "status", None),
                "score_after": getattr(ce, "score_after", None),
                "scored_rows": getattr(ce, "scored_rows", None),
            },
        }

    res = client.run_operation(
        operation="datasets.custom_evals.audit_explanations",
        dataset_name="beyond_canopy_explanations_audit",
        row_count=len(audit_rows),
        fn=_live_custom_eval,
    )

    total = len(records)
    passed = total - len(flagged_items)
    pass_rate = round(passed / max(1, total), 4)
    report = {
        "source_mode": source_mode,
        "total_audited": total,
        "passed": passed,
        "flagged_count": len(flagged_items),
        "pass_rate": pass_rate,
        "flagged_items": flagged_items,
        "adaption_custom_eval": {
            "status": res["status"],
            "reason": res["reason"],
            "result_id_or_link": res["result_id_or_link"],
            "data": res["data"],
        },
    }

    out_path = cfg.paths.resolve(cfg.paths.adaption_explanations_audit_json, root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
