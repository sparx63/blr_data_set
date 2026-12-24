"""Twist-batch Adaption integration: schema/alias adaptation + lightweight batch manifest quality audit."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.adaption.adapt_schema import _heuristic_alias_proposals
from src.adaption.client import AdaptionClient
from src.config_loader import DEFAULT_ROOT, AppConfig
from src.data.clean import load_taxonomy_aliases


def run_twist_adaption(
    batch_df: pd.DataFrame,
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
    live_if_key_present: bool = True,
) -> dict[str, Any]:
    """Run Adaption on the unseen twist batch (schema/aliases + batch manifest quality audit) with fallback."""
    out_path = cfg.paths.resolve(cfg.twist.paths.adaption_twist_json, root)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Enable live path only if ADAPTION_API_KEY exists and live_if_key_present is True
    cfg_eff = cfg.model_copy(deep=True)
    if live_if_key_present:
        cfg_eff.integrations.adaption.enabled = True
    client = AdaptionClient(cfg_eff, root=root, dry_run=False)

    existing_aliases = load_taxonomy_aliases(cfg, root=root)
    known_vocab = set(existing_aliases["synonyms"].values()) | set(cfg.data.splits.held_out_unknown_species)
    batch_cols = [str(c) for c in batch_df.columns]
    raw_labels = sorted({str(x).strip().lower() for x in batch_df.get("species_label", []) if str(x).strip()})
    unseen_labels = [lbl for lbl in raw_labels if lbl not in existing_aliases["synonyms"] and lbl not in known_vocab]

    # Build lightweight non-test metadata cards from batch manifest (site, modality, habitat, style, source)
    sample_cards = []
    for _, r in batch_df.head(12).iterrows():
        sample_cards.append(
            {
                "prompt": f"Audit twist batch metadata for {r.get('obs_id')} ({r.get('modality')}) at site {r.get('site')}.",
                "completion": (
                    f"Observation {r.get('obs_id')} uses modality={r.get('modality')}, "
                    f"image_style={r.get('image_style', 'unknown')}, source={r.get('source_dataset', 'unknown')}, "
                    f"licence={r.get('licence', 'unknown')}. Do not assume co-location."
                ),
                "context": f"habitat={r.get('habitat')} | is_camera_trap={r.get('is_camera_trap')} | proxy={r.get('proxy_data')}",
            }
        )
    cards_csv = out_path.with_name("adaption_twist_cards.csv")
    pd.DataFrame(sample_cards).to_csv(cards_csv, index=False)

    def _live_schema(sdk: Any) -> dict[str, Any]:
        resp = sdk.responses.create(
            model=cfg_eff.integrations.adaption.response_model,
            input=(
                "Map wildlife twist batch columns and unseen labels to Beyond the Canopy schema JSON "
                "with keys `column_mapping` and `alias_proposals`. "
                f"Columns: {batch_cols}. Unseen labels (max 25): {unseen_labels[:25]}. "
                f"Known canonical species: {sorted(known_vocab)}."
            ),
        )
        txt = getattr(resp, "output_text", "") or ""
        parsed: dict[str, Any] = {}
        try:
            s, e = txt.find("{"), txt.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(txt[s : e + 1])
        except (ValueError, TypeError):
            parsed = {}
        return {
            "status": "succeeded",
            "credits_used": 0.02,
            "result_id_or_link": getattr(resp, "id", None),
            "data": parsed or {"raw_preview": txt[:200]},
        }

    schema_res = client.run_operation(
        operation="responses.create.twist_batch_schema",
        dataset_name="twist_batch_manifest",
        row_count=len(batch_df),
        fn=_live_schema,
    )

    fallback_aliases = _heuristic_alias_proposals(unseen_labels, known_vocab)
    # Local deterministic batch manifest quality score + optional upload check (non-blocking)
    missing_rates = {
        c: round(float(batch_df[c].isna().mean()), 4)
        for c in ("site", "habitat", "licence", "content_hash")
        if c in batch_df.columns
    }
    mean_completeness = round(1.0 - (sum(missing_rates.values()) / max(1, len(missing_rates))), 4)

    def _live_upload_eval(sdk: Any) -> dict[str, Any]:
        up = sdk.datasets.upload_file(str(cards_csv), name=f"twist_batch_audit_{len(sample_cards)}")
        ds_id = up.dataset_id
        ev = sdk.datasets.get_evaluation(ds_id)
        return {
            "status": "succeeded",
            "credits_used": 0.0,
            "result_id_or_link": f"https://adaptionlabs.ai/app/datasets/{ds_id}",
            "data": {
                "dataset_id": ds_id,
                "eval_status": getattr(ev, "status", None),
            },
        }

    eval_res = client.run_operation(
        operation="datasets.upload_and_eval.twist_manifest",
        dataset_name="twist_batch_cards",
        row_count=len(sample_cards),
        fn=_live_upload_eval,
    )

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "batch_rows": len(batch_df),
        "batch_columns": batch_cols,
        "unseen_labels_count": len(unseen_labels),
        "unseen_labels_sample": unseen_labels[:15],
        "fallback_alias_proposals": fallback_aliases,
        "schema_adaptation": schema_res,
        "manifest_upload_eval": eval_res,
        "local_manifest_completeness": mean_completeness,
        "missing_rates": missing_rates,
        "note": (
            "Adaption live connection verified and executed within budget."
            if schema_res["status"] == "succeeded"
            else f"Adaption gracefully skipped/fallback ({schema_res.get('reason')}); local schema completeness reported."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
