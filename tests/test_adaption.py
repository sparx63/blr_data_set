"""Tests for src/adaption/ scaffold: dry-run, skipped modes, usage logging, grounding audit, and synthetic isolation."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaption.audit_explanations import _check_explanation_rules
from src.adaption.client import AdaptionClient
from src.adaption.run import run_steps
from src.adaption.synthetic import run_synthetic
from src.config_loader import load_config


def test_client_dry_run_skipped_and_retry_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg.integrations.adaption.backoff_base_s = 0.001

    # 1. Dry-run mode
    dry_client = AdaptionClient(cfg, root=tmp_path, dry_run=True)
    dry_res = dry_client.run_operation(
        operation="datasets.adapt.test",
        dataset_name="test_ds",
        row_count=10,
        fn=lambda _sdk: {"status": "succeeded"},
    )
    assert dry_res["status"] == "dry_run"

    # 2. Missing key -> skipped mode
    skip_client = AdaptionClient(cfg, root=tmp_path, dry_run=False)
    skip_res = skip_client.run_operation(
        operation="datasets.invent.test",
        dataset_name="test_ds_2",
        row_count=5,
        fn=lambda _sdk: {"status": "succeeded"},
    )
    assert skip_res["status"] == "skipped"
    assert skip_res["reason"] == "missing_api_key"

    # 3. API failure -> retries with backoff and returns skipped cleanly
    monkeypatch.setenv("ADAPTION_API_KEY", "pt_test_dummy_key")
    cfg.integrations.adaption.enabled = True
    cfg.integrations.adaption.max_retries = 2
    fail_client = AdaptionClient(cfg, root=tmp_path, dry_run=False)
    monkeypatch.setattr(fail_client, "_get_sdk_client", lambda: object())
    attempts = {"n": 0}

    def _boom(_sdk):
        attempts["n"] += 1
        raise RuntimeError("simulated 429 rate limit")

    err_res = fail_client.run_operation(
        operation="responses.create.test",
        dataset_name="test_ds_3",
        row_count=3,
        fn=_boom,
    )
    assert attempts["n"] == 2
    assert err_res["status"] == "skipped"
    assert "api_error" in err_res["reason"]

    # Usage log has all 3 records with required schema keys
    log_lines = fail_client.usage_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 3
    for line in log_lines:
        entry = json.loads(line)
        assert {
            "timestamp",
            "operation",
            "dataset_name",
            "row_count",
            "status",
            "credits_used",
            "result_id_or_link",
        } <= set(entry.keys())

    # Budget guard
    assert fail_client.check_estimate_within_budget(5.0) is True
    assert fail_client.check_estimate_within_budget(999.0) is False


def test_adaption_scaffold_end_to_end_and_synthetic_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "outputs").mkdir(parents=True)
    (tmp_path / "data" / "clean").mkdir(parents=True)

    shutil.copy2(ROOT / "configs" / "taxonomy_aliases.yaml", tmp_path / "configs" / "taxonomy_aliases.yaml")
    (tmp_path / "outputs" / "data_profile.json").write_text(
        json.dumps({"root": str(tmp_path), "tables": [{"file": "twist.csv", "unmapped_columns": ["observer_notes"]}]}),
        encoding="utf-8",
    )
    (tmp_path / "outputs" / "audit_report.json").write_text(
        json.dumps({"label_distribution": {"bird": 10, "wild_birds": 3, "tree_frogs": 2}}),
        encoding="utf-8",
    )
    (tmp_path / "data" / "clean" / "splits.json").write_text(
        json.dumps({"train": ["OBS_1"], "test_known": ["OBS_2"], "test_unknown": ["OBS_3"], "test_noise": ["OBS_4"]}),
        encoding="utf-8",
    )

    out = run_steps("all", cfg_path=ROOT / "configs" / "default.yaml", dry_run=False, root=tmp_path)
    assert out["credits_spent"] == 0.0
    assert out["curate"]["mode"] == "skipped"
    assert out["curate"]["curated_rows"] >= 1

    # Alias proposal written separately without mutating taxonomy_aliases.yaml
    proposed = yaml.safe_load((tmp_path / "configs" / "taxonomy_aliases_proposed.yaml").read_text(encoding="utf-8"))
    assert proposed["review_required"] is True
    assert proposed["proposed_synonyms"].get("wild_birds") == "bird"
    assert proposed["proposed_synonyms"].get("tree_frogs") == "frog"

    # Explanation audit passes cleanly on v2 mock fixtures and catches thermal/species violations
    assert out["audit"]["pass_rate"] == 1.0
    bad_flags = _check_explanation_rules(
        {
            "obs_id": "BAD_1",
            "state": "potential_unknown",
            "species": None,
            "habitat": {"habitat": "shola_forest"},
            "explanation": "Satellite thermal LST detected an animal and classified as frog in dry_deciduous habitat.",
            "fusion": {"candidate": "frog"},
        }
    )
    assert "unsupported_thermal_animal_claim" in bad_flags
    assert "overclaimed_species_on_non_known_state" in bad_flags

    # Synthetic rows strictly labelled and blocked from leaking into test splits
    synth_df = pd.read_csv(tmp_path / "data" / "clean" / "synthetic_edge_cases.csv")
    assert len(synth_df) == cfg.integrations.adaption.max_synthetic_rows
    assert synth_df["is_synthetic"].all()
    assert synth_df["source_dataset"].str.startswith("SYNTHETIC_").all()

    (tmp_path / "data" / "clean" / "splits.json").write_text(
        json.dumps({"test_unknown": ["SYNTH_EDGE_0000"]}),
        encoding="utf-8",
    )
    leak_client = AdaptionClient(cfg, root=tmp_path, dry_run=True)
    with pytest.raises(AssertionError, match="leaked into test_unknown"):
        run_synthetic(leak_client, cfg, root=tmp_path)


def test_adaption_cli_dry_run_on_repo(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "clean").mkdir(parents=True, exist_ok=True)
    for fn in ("taxonomy_aliases.yaml",):
        if (ROOT / "configs" / fn).exists():
            shutil.copy2(ROOT / "configs" / fn, tmp_path / "configs" / fn)
    for fn in ("data_profile.json", "audit_report.json", "predictions.json"):
        if (ROOT / "outputs" / fn).exists():
            shutil.copy2(ROOT / "outputs" / fn, tmp_path / "outputs" / fn)
    if (ROOT / "data" / "clean" / "splits.json").exists():
        shutil.copy2(ROOT / "data" / "clean" / "splits.json", tmp_path / "data" / "clean" / "splits.json")

    proc = subprocess.run(
        [sys.executable, "-m", "src.adaption.run", "--step", "all", "--dry-run", "--root", str(tmp_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["dry_run"] is True
    assert summary["credits_spent"] == 0.0
    assert Path(summary["usage_log"]).exists()
    assert Path(summary["curate"]["output_csv"]).exists()
    assert Path(summary["synthetic"]["output_csv"]).exists()
