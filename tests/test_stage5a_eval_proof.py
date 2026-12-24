"""Stage 5A tests: Demo Pack, Eval Pack, Nilgiris CC separation, and deterministic Unknown-Detection Proof."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.prove_unknown import (
    evaluate_held_out_run,
    expand_excluded_aliases,
    load_alias_table,
)
from src.config_loader import load_config

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def test_demo_pack_structure_and_no_alias_leakage() -> None:
    demo_dir = ROOT / "data" / "demo_pack"
    mirror_dir = ROOT.parent / "biodiversity_data"
    assert demo_dir.exists()
    assert mirror_dir.exists()

    for base in (demo_dir, mirror_dir):
        assert (base / "MANIFEST.csv").exists()
        assert (base / "known_species.yaml").exists()
        assert (base / "README.md").exists()

    audio_known = list((demo_dir / "audio" / "known").glob("*.wav"))
    audio_noise = list((demo_dir / "audio" / "noise").glob("*.wav"))
    img_known = list((demo_dir / "images" / "known").glob("*.*"))
    assert 8 <= len(audio_known) <= 10
    assert len(audio_noise) == 5
    assert len(img_known) == 10

    unk_dirs = sorted(p.name for p in (demo_dir / "unknown_test").iterdir() if p.is_dir())
    assert len(unk_dirs) == 3
    for d in unk_dirs:
        assert len(list((demo_dir / "unknown_test" / d).iterdir())) == 5

    ks = yaml.safe_load((demo_dir / "known_species.yaml").read_text(encoding="utf-8"))
    alias_table = load_alias_table(ROOT / "configs" / "taxonomy_aliases.yaml")
    excl_all = expand_excluded_aliases(unk_dirs, alias_table)
    known_set = {str(s).strip().lower() for s in ks["known_species"]}
    assert not (known_set & excl_all), f"Held-out species/alias leaked into known_species.yaml: {known_set & excl_all}"

    # Verify allowed_aliases in known_species.yaml do not target excluded unknown species
    for alias, target in (ks.get("allowed_aliases") or {}).items():
        assert str(alias).lower() not in excl_all
        assert str(target).lower() not in excl_all


def test_eval_pack_zero_leakage_and_camera_trap_separation() -> None:
    eval_manifest = ROOT / "data" / "eval_pack" / "eval_manifest.parquet"
    assert eval_manifest.exists(), "Run `python -m scripts.build_eval_pack --config configs/default.yaml` first"
    df = pd.read_parquet(eval_manifest)

    demo_hashes = {
        _sha256(p)
        for p in (ROOT / "data" / "demo_pack").rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".jpg", ".jpeg", ".png"}
    }
    eval_hashes = set(df["content_hash"].astype(str))
    assert len(demo_hashes & eval_hashes) == 0, "Hash overlap between demo_pack and eval_pack"

    # Zero content_hash or group_id straddling across train/calib/val_known/test_known/test_noise
    core = df[df["split"] != "nilgiris_extension"]
    assert int((core.groupby("content_hash")["split"].nunique() > 1).sum()) == 0
    assert int((core.groupby("group_id")["split"].nunique() > 1).sum()) == 0

    # All citizen-science field photos must never be flagged as camera traps
    ext_imgs = df[(df["is_nilgiris_extension"] == True) & (df["modality"] == "image")]
    if len(ext_imgs) > 0:
        assert not bool(ext_imgs["is_camera_trap"].any())
        assert set(ext_imgs["image_style"]) == {"naturalist_field_photo"}

    # Every row discloses a licence and source_url
    assert df["licence"].notna().all() and (df["licence"].astype(str).str.len() > 0).all()
    assert df["source_url"].notna().all()


def test_expand_excluded_aliases_catches_synonyms() -> None:
    alias_table = load_alias_table(ROOT / "configs" / "taxonomy_aliases.yaml")
    excl = expand_excluded_aliases(["frog", "bobcat", "bird"], alias_table)
    assert {"frog", "anuran", "amphibian", "bobcat", "lynx_rufus", "bird", "chirping_birds"} <= excl


def test_evaluate_held_out_run_deterministic_and_no_leak() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    alias_table = load_alias_table(ROOT / "configs" / "taxonomy_aliases.yaml")
    rng = np.random.default_rng(77)

    # Synthetic separable 32-d feature space (in-distribution known clusters + separated unknown cluster)
    rows = []
    cache_map = {}
    species_defs = [("bird", 0), ("dog", 1), ("cat", 2), ("frog", 3)]
    split_plan = [("train", 16), ("calib", 8), ("val_known", 6), ("test_known", 12)]

    for sp, idx in species_defs:
        center = np.zeros(32, dtype=np.float32)
        center[idx * 4 : (idx + 1) * 4] = 3.0
        for sp_name, count in split_plan:
            for j in range(count):
                oid = f"syn_{sp}_{sp_name}_{j}"
                vec = center + rng.normal(0, 0.35, size=32).astype(np.float32)
                rows.append(
                    {
                        "obs_id": oid,
                        "modality": "audio",
                        "species_label": sp,
                        "is_animal": True,
                        "is_labelled": True,
                        "split": sp_name,
                        "site": "syn_site",
                        "habitat": "syn_hab",
                        "elevation_m": 1500.0,
                        "timestamp": "2024-02-01T10:00:00Z",
                    }
                )
                cache_map[oid] = {
                    "embedding": vec,
                    "p_biological": 0.92,
                    "bio_gate_passed": True,
                    "is_noise": False,
                    "quality": 0.9,
                    "untrusted_empty": False,
                    "borderline_detector": False,
                }

    for j in range(32):
        oid = f"syn_noise_{j}"
        rows.append(
            {
                "obs_id": oid,
                "modality": "audio",
                "species_label": "noise",
                "is_animal": False,
                "is_labelled": True,
                "split": "test_noise",
                "site": "syn_site",
                "habitat": "syn_hab",
                "elevation_m": 1500.0,
                "timestamp": "2024-02-01T10:00:00Z",
            }
        )
        cache_map[oid] = {
            "embedding": rng.normal(0, 0.5, size=32).astype(np.float32),
            "p_biological": 0.05,
            "bio_gate_passed": False,
            "is_noise": True,
            "quality": 0.6,
            "untrusted_empty": False,
            "borderline_detector": False,
        }

    syn_df = pd.DataFrame(rows)
    res1 = evaluate_held_out_run(
        run_id="syn_check",
        modality="audio",
        held_out=["frog"],
        sub_df=syn_df,
        cache_map=cache_map,
        alias_table=alias_table,
        cfg=cfg,
        root=ROOT,
        seed=42,
    )
    res2 = evaluate_held_out_run(
        run_id="syn_check",
        modality="audio",
        held_out=["frog"],
        sub_df=syn_df,
        cache_map=cache_map,
        alias_table=alias_table,
        cfg=cfg,
        root=ROOT,
        seed=42,
    )
    assert res1["auroc_fused"] == res2["auroc_fused"]
    assert res1["at_fixed_90pct_known_recall"] == res2["at_fixed_90pct_known_recall"]
    assert res1["forced_guess_baseline"]["unknown_accuracy"] == 0.0
    assert res1["auroc_fused"] > 0.90
    assert all(res1["leakage_checks"][k] is False for k in res1["leakage_checks"])
