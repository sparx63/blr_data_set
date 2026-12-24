"""Generate synthetic edge cases ONLY for Adaption-supported modalities (text & image metadata)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.adaption.client import AdaptionClient
from src.config_loader import DEFAULT_ROOT, AppConfig

# Verified from adaption-api-docs & adaption-python: audio is NOT supported; only text & image/metadata.
SUPPORTED_MODALITIES = ("text_field_note", "low_quality_image_metadata")

_OFFLINE_EDGE_CASES = [
    {
        "edge_kind": "text_field_note",
        "prompt": "Short acoustic field log: 1.2s high-pitched nocturnal call in heavy mist at Ooty_Shola, low SNR.",
        "completion": "Route to ambiguous or potential_unknown queue; insufficient duration/SNR for confident species call.",
        "quality_note": "short_duration_low_snr_note",
    },
    {
        "edge_kind": "low_quality_image_metadata",
        "prompt": "Camera-trap metadata: blur_var=14.2, brightness=0.09, night IR rain droplet occlusion, detector_conf=0.19.",
        "completion": "Borderline MegaDetector confidence under rain/night blur; mark ambiguous for human review.",
        "quality_note": "low_blur_dark_ir_metadata",
    },
    {
        "edge_kind": "low_quality_image_metadata",
        "prompt": "Camera-trap metadata: brightness=0.98 overexposed flash, contrast_std=3.1, no animal box detected.",
        "completion": "Overexposed empty frame; filter as noise unless paired acoustic signal passes biological gate.",
        "quality_note": "overexposed_empty_metadata",
    },
    {
        "edge_kind": "text_field_note",
        "prompt": "Field observer note: brief whistle near Coonoor tea edge at dawn; overlapping bulbul chorus.",
        "completion": "Multi-species overlap noted; record top-k candidates and preserve uncertainty without force-naming.",
        "quality_note": "overlapping_chorus_note",
    },
]


def _assert_no_test_split_leakage(synthetic_ids: set[str], cfg: AppConfig, root: Path) -> None:
    splits_path = cfg.paths.resolve(cfg.paths.splits_json, root)
    if not splits_path.exists():
        return
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    for test_key in ("test_known", "test_unknown", "test_noise"):
        leaked = synthetic_ids & set(splits.get(test_key, []))
        assert not leaked, f"Synthetic rows leaked into {test_key}: {sorted(leaked)}"


def run_synthetic(
    client: AdaptionClient,
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    """Generate clearly labelled synthetic text/metadata edge cases, strictly excluded from test splits."""
    max_rows = min(int(cfg.integrations.adaption.max_synthetic_rows), 5000)

    def _live_invent(sdk: Any) -> dict[str, Any]:
        invent_prompt = (
            "Generate short wildlife biodiversity triage edge cases covering: "
            "(1) brief ambiguous field observation notes, and "
            "(2) degraded camera-trap image metadata (night IR blur, glare, partial occlusion). "
            "Do NOT generate audio file paths. Keep answers conservative and never claim satellites detect animals."
        )
        est = sdk.datasets.invent(
            dataset_prompt=invent_prompt,
            rows=max_rows,
            estimate=True,
        )
        est_credits = float(getattr(est, "estimated_credits", 0.0) or 0.0)
        if not client.check_estimate_within_budget(est_credits):
            return {
                "status": "skipped",
                "reason": f"estimate {est_credits} exceeds budget {cfg.integrations.adaption.max_credit_budget}",
                "credits_used": 0.0,
                "result_id_or_link": None,
                "data": None,
            }
        ds = sdk.datasets.invent(
            dataset_prompt=invent_prompt,
            rows=max_rows,
            name="beyond_canopy_synthetic_edge_cases",
            idempotency_key=f"beyond-canopy-synth-edge-{max_rows}",
        )
        ds_id = ds.id
        sdk.datasets.wait_for_completion(ds_id)
        tmp_jsonl = cfg.paths.resolve(cfg.paths.adaption_synthetic_csv, root).with_suffix(".live.jsonl")
        tmp_jsonl.parent.mkdir(parents=True, exist_ok=True)
        sdk.datasets.download(ds_id, file_format="jsonl").write_to_file(str(tmp_jsonl))
        rows = [json.loads(line) for line in tmp_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {
            "status": "succeeded",
            "credits_used": est_credits,
            "result_id_or_link": f"https://adaptionlabs.ai/app/datasets/{ds_id}",
            "data": rows,
        }

    res = client.run_operation(
        operation="datasets.invent.synthetic_edge_cases",
        dataset_name="beyond_canopy_synthetic_edge_cases",
        row_count=max_rows,
        fn=_live_invent,
    )

    records: list[dict[str, Any]] = []
    if res["status"] == "succeeded" and isinstance(res["data"], list) and res["data"]:
        for i, item in enumerate(res["data"][:max_rows]):
            records.append(
                {
                    "obs_id": f"SYNTH_EDGE_{i:04d}",
                    "edge_kind": "text_or_image_metadata",
                    "prompt": item.get("enhanced_prompt", ""),
                    "completion": item.get("enhanced_completion", ""),
                    "quality_note": "adaption_invent_synthetic",
                    "is_synthetic": True,
                    "source_dataset": "SYNTHETIC_ADAPTION_INVENT",
                    "allowed_split": "train_synthetic",
                }
            )
    else:
        for i in range(max_rows):
            tmpl = _OFFLINE_EDGE_CASES[i % len(_OFFLINE_EDGE_CASES)]
            records.append(
                {
                    "obs_id": f"SYNTH_EDGE_{i:04d}",
                    "edge_kind": tmpl["edge_kind"],
                    "prompt": tmpl["prompt"],
                    "completion": tmpl["completion"],
                    "quality_note": tmpl["quality_note"],
                    "is_synthetic": True,
                    "source_dataset": "SYNTHETIC_OFFLINE_EDGE",
                    "allowed_split": "train_synthetic",
                }
            )

    synth_ids = {r["obs_id"] for r in records}
    _assert_no_test_split_leakage(synth_ids, cfg, root)

    out_csv = cfg.paths.resolve(cfg.paths.adaption_synthetic_csv, root)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_csv, index=False)

    return {
        "status": res["status"],
        "reason": res["reason"],
        "supported_modalities_only": list(SUPPORTED_MODALITIES),
        "rows_generated": len(records),
        "all_marked_synthetic": all(r["is_synthetic"] for r in records),
        "output_csv": str(out_csv),
    }
