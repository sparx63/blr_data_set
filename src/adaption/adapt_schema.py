"""Propose taxonomy aliases and schema mappings for 12th-hour data twists via Adaption."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from src.adaption.client import AdaptionClient
from src.config_loader import DEFAULT_ROOT, AppConfig
from src.data.clean import load_taxonomy_aliases


def _heuristic_alias_proposals(unseen_labels: list[str], known_vocab: set[str]) -> dict[str, str]:
    proposals: dict[str, str] = {}
    for raw in unseen_labels:
        s = re.sub(r"\s+", "_", str(raw).strip().lower())
        if not s:
            continue
        # Basic plural / substring matching for safe human-reviewed proposals.
        if s.endswith("s") and s[:-1] in known_vocab:
            proposals[s] = s[:-1]
        elif "bird" in s and "bird" in known_vocab:
            proposals[s] = "bird"
        elif "frog" in s or "toad" in s:
            proposals[s] = "frog"
        elif "dog" in s or "canis" in s:
            proposals[s] = "dog"
        elif "cat" in s or "felis" in s:
            proposals[s] = "cat"
    return proposals


def run_adapt_schema(
    client: AdaptionClient,
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
) -> dict[str, Any]:
    """Read outputs/data_profile.json & audit_report.json, propose aliases/schema for human review."""
    profile_path = cfg.paths.resolve(cfg.paths.data_profile_json, root)
    audit_path = cfg.paths.resolve(cfg.paths.audit_report_json, root)
    proposed_path = cfg.paths.resolve(cfg.paths.taxonomy_aliases_proposed_yaml, root)

    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else {"tables": []}
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {"label_distribution": {}}

    existing_aliases = load_taxonomy_aliases(cfg, root=root)
    known_targets = set(existing_aliases["synonyms"].values()) | set(cfg.data.splits.held_out_unknown_species)
    raw_labels = [k for k in (audit.get("label_distribution") or {}) if k != "__unlabelled__"]
    unseen_labels = [
        lbl
        for lbl in raw_labels
        if lbl not in existing_aliases["synonyms"]
        and lbl not in existing_aliases["noise_labels"]
        and lbl not in known_targets
    ]
    unmapped_cols = []
    for tbl in profile.get("tables") or []:
        for col in tbl.get("unmapped_columns") or []:
            unmapped_cols.append({"table": tbl.get("file"), "column": col})

    prompt_text = (
        "Given these unmapped wildlife dataset columns and unseen species labels, propose a JSON object "
        "with keys `proposed_synonyms` (map unseen_label -> canonical_species) and `proposed_column_roles` "
        "(map column -> obs_id|file_path|species_label|site|device|timestamp|habitat|elevation). "
        f"Known canonical targets: {sorted(known_targets)}. "
        f"Unseen labels: {unseen_labels[:40]}. Unmapped columns: {unmapped_cols[:30]}."
    )

    def _live_schema(sdk: Any) -> dict[str, Any]:
        resp = sdk.responses.create(
            model=cfg.integrations.adaption.response_model,
            input=prompt_text,
        )
        txt = getattr(resp, "output_text", "") or ""
        parsed: dict[str, Any] = {}
        try:
            start = txt.find("{")
            end = txt.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(txt[start : end + 1])
        except Exception:  # noqa: BLE001
            parsed = {}
        return {
            "status": "succeeded",
            "credits_used": 0.05,
            "result_id_or_link": getattr(resp, "id", None),
            "data": parsed,
        }

    res = client.run_operation(
        operation="responses.create.adapt_schema",
        dataset_name=Path(profile.get("root", "data_profile")).name,
        row_count=len(unseen_labels) + len(unmapped_cols),
        fn=_live_schema,
    )

    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    proposed_synonyms = (
        data.get("proposed_synonyms") if data else _heuristic_alias_proposals(unseen_labels, known_targets)
    )
    proposed_cols = data.get("proposed_column_roles") if data else {}

    payload = {
        "review_required": True,
        "status": res["status"],
        "reason": res["reason"],
        "note": "Review and merge approved entries manually into configs/taxonomy_aliases.yaml before re-running Stage 2.",
        "unseen_labels_inspected": unseen_labels,
        "unmapped_columns_inspected": unmapped_cols,
        "proposed_synonyms": proposed_synonyms or {},
        "proposed_column_roles": proposed_cols or {},
    }
    proposed_path.parent.mkdir(parents=True, exist_ok=True)
    proposed_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return payload
