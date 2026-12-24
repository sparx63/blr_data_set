"""Stage 2 tests: messy discovery, media integrity audit, reproducible cleaning, manifest schema, and split leakage checks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.data.build import run_data_build
from src.data.manifest import MANIFEST_COLUMNS
from src.data.splits import EVAL_SPLITS


def _make_wav(path: Path, freq: float, amp: float = 0.25, sr: int = 16000, dur_s: float = 1.0) -> None:
    t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    y = amp * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(path), y, sr)


def _make_img(path: Path, color: tuple[int, int, int], pattern: bool = True) -> None:
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    if pattern:
        arr[16:48, 16:48] = (200, 180, 90)
    Image.fromarray(arr).save(path, format="JPEG")


def test_messy_fixture_discovery_audit_clean_manifest_splits(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    # Ensure taxonomy aliases resolve relative to repo config.
    cfg.paths.taxonomy_aliases_yaml = str(ROOT / "configs" / "taxonomy_aliases.yaml")

    messy = tmp_path / "messy_root"
    (messy / "audio").mkdir(parents=True)
    (messy / "images").mkdir(parents=True)

    # Audio fixtures: valid biological calls, silent clip, corrupt file, orphan clip, exact dup
    _make_wav(messy / "audio" / "bird_1.wav", freq=1200.0)
    _make_wav(messy / "audio" / "bird_2.wav", freq=1400.0)
    _make_wav(messy / "audio" / "dog_1.wav", freq=400.0)
    _make_wav(messy / "audio" / "frog_1.wav", freq=800.0)  # held-out unknown
    _make_wav(messy / "audio" / "wind_1.wav", freq=90.0)
    _make_wav(messy / "audio" / "silent.wav", freq=100.0, amp=0.0)
    _make_wav(messy / "audio" / "orphan_unlabelled.wav", freq=1000.0)
    shutil.copy2(messy / "audio" / "bird_1.wav", messy / "audio" / "bird_1_copy.wav")
    (messy / "audio" / "corrupt.wav").write_bytes(b"NOT_A_WAV_FILE")

    # Image fixtures: valid, duplicate, all-black, corrupt, conflict
    _make_img(messy / "images" / "cat_1.jpg", (40, 110, 60), pattern=True)
    shutil.copy2(messy / "images" / "cat_1.jpg", messy / "images" / "cat_1_near_or_exact.jpg")
    _make_img(messy / "images" / "all_black.jpg", (0, 0, 0), pattern=False)
    _make_img(messy / "images" / "conflict_img.jpg", (80, 90, 120), pattern=True)
    (messy / "images" / "corrupt.jpg").write_bytes(b"NOT_A_JPEG")

    # Messy CSV with unusual column names, synonyms, missing columns (device/habitat/elevation absent), missing file row, and conflict
    rows = [
        {
            "recording_file": "audio/bird_1.wav",
            "taxon": "Chirping Birds",
            "station": "Ooty_Shola",
            "recorded_at": "2026-12-19T06:00:00",
        },
        {
            "recording_file": "audio/bird_1_copy.wav",
            "taxon": "bird",
            "station": "Ooty_Shola",
            "recorded_at": "2026-12-19T06:01:00",
        },
        {
            "recording_file": "audio/bird_2.wav",
            "taxon": "avian",
            "station": "Avalanche",
            "recorded_at": "2026-12-19T06:05:00",
        },
        {
            "recording_file": "audio/dog_1.wav",
            "taxon": "domestic dog",
            "station": "Coonoor",
            "recorded_at": "2026-12-19T07:00:00",
        },
        {
            "recording_file": "audio/frog_1.wav",
            "taxon": "frog",
            "station": "Pykara",
            "recorded_at": "2026-12-19T21:00:00",
        },
        {
            "recording_file": "audio/wind_1.wav",
            "taxon": "noise",
            "station": "Sigur",
            "recorded_at": "2026-12-19T14:00:00",
        },
        {
            "recording_file": "audio/silent.wav",
            "taxon": "noise",
            "station": "Sigur",
            "recorded_at": "2026-12-19T14:05:00",
        },
        {
            "recording_file": "audio/corrupt.wav",
            "taxon": "bird",
            "station": "Sigur",
            "recorded_at": "2026-12-19T14:10:00",
        },
        {
            "recording_file": "audio/missing_ghost.wav",
            "taxon": "bird",
            "station": "Sigur",
            "recorded_at": "2026-12-19T14:15:00",
        },
        {
            "recording_file": "images/cat_1.jpg",
            "taxon": "felis catus",
            "station": "Mudumalai",
            "recorded_at": "2026-12-19T08:00:00",
        },
        {
            "recording_file": "images/cat_1_near_or_exact.jpg",
            "taxon": "cat",
            "station": "Mudumalai",
            "recorded_at": "2026-12-19T08:01:00",
        },
        {
            "recording_file": "images/all_black.jpg",
            "taxon": "empty",
            "station": "Mudumalai",
            "recorded_at": "2026-12-19T02:00:00",
        },
        {
            "recording_file": "images/corrupt.jpg",
            "taxon": "cat",
            "station": "Mudumalai",
            "recorded_at": "2026-12-19T02:05:00",
        },
        {
            "recording_file": "images/conflict_img.jpg",
            "taxon": "cat",
            "station": "Coonoor",
            "recorded_at": "2026-12-19T09:00:00",
        },
        {
            "recording_file": "images/conflict_img.jpg",
            "taxon": "dog",
            "station": "Coonoor",
            "recorded_at": "2026-12-19T09:00:00",
        },
    ]
    pd.DataFrame(rows).to_csv(messy / "messy_labels.csv", index=False)

    proj_1 = tmp_path / "proj_1"
    res_1 = run_data_build(messy, cfg, project_root=proj_1)

    assert Path(res_1["profile_path"]).exists()
    assert Path(res_1["audit_report_path"]).exists()
    assert Path(res_1["data_audit_md_path"]).exists()
    assert Path(res_1["cleaning_log_path"]).exists()
    assert Path(res_1["manifest_paths"]["parquet"]).exists()
    assert Path(res_1["manifest_paths"]["csv"]).exists()
    assert Path(res_1["splits_path"]).exists()

    audit_rep = json.loads(Path(res_1["audit_report_path"]).read_text(encoding="utf-8"))
    assert audit_rep["modality_summary"]["audio"]["corrupt_count"] == 1
    assert audit_rep["modality_summary"]["image"]["corrupt_count"] == 1
    assert audit_rep["modality_summary"]["audio"]["silent_audio_count"] == 1
    assert audit_rep["modality_summary"]["image"]["all_black_count"] == 1
    assert audit_rep["exact_duplicates_count"] >= 2
    assert audit_rep["annotation_conflicts_count"] >= 1
    assert res_1["cleaning_summary"]["conflicts_withheld"] == 1
    assert audit_rep["files_with_no_label_count"] >= 1
    assert audit_rep["rows_with_no_file_count"] == 1

    manifest = pd.read_parquet(res_1["manifest_paths"]["parquet"])
    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert "bird" in set(manifest["species_label"].dropna())
    assert "dog" in set(manifest["species_label"].dropna())
    assert "cat" in set(manifest["species_label"].dropna())
    # Conflicting row had label withheld and flagged
    conflict_rows = manifest[manifest["quality_flags"].str.contains("annotation_conflict", na=False)]
    assert len(conflict_rows) == 1
    assert bool(conflict_rows.iloc[0]["is_labelled"]) is False
    # Missing metadata explicitly flagged
    assert manifest["quality_flags"].str.contains("missing_device", na=False).all()

    # Zero content_hash or group_id leakage across splits
    eval_df = manifest[manifest["split"].isin(EVAL_SPLITS)]
    assert (eval_df.groupby("content_hash")["split"].nunique() <= 1).all()
    assert (eval_df.groupby("group_id")["split"].nunique() <= 1).all()
    assert "frog_1.wav" in " ".join(eval_df[eval_df["split"] == "test_unknown"]["file_path"].tolist())

    # Reproducibility check: cleaning log and splits match identically on second run
    proj_2 = tmp_path / "proj_2"
    res_2 = run_data_build(messy, cfg, project_root=proj_2)
    assert Path(res_1["cleaning_log_path"]).read_text(encoding="utf-8") == Path(res_2["cleaning_log_path"]).read_text(
        encoding="utf-8"
    )
    assert Path(res_1["splits_path"]).read_text(encoding="utf-8") == Path(res_2["splits_path"]).read_text(
        encoding="utf-8"
    )


def test_baseline_proxy_pack_build_and_zero_leakage() -> None:
    # Verify baseline observations.csv has no cross-split file overlap
    obs_csv = ROOT / "data" / "clean" / "observations.csv"
    obs_df = pd.read_csv(obs_csv)
    aud_splits = obs_df[obs_df["audio_file"].fillna("") != ""].groupby("audio_file")["split"].nunique()
    img_splits = obs_df[obs_df["image_file"].fillna("") != ""].groupby("image_file")["split"].nunique()
    assert (aud_splits <= 1).all(), f"Audio split leakage: {aud_splits[aud_splits > 1].to_dict()}"
    assert (img_splits <= 1).all(), f"Image split leakage: {img_splits[img_splits > 1].to_dict()}"

    # Verify one-command CLI build on baseline proxy pack
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.build",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--root",
            str(ROOT / "data" / "raw" / "working"),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["is_proxy_data"] is True
    assert Path(summary["manifest_paths"]["proxy_parquet"]).exists()
    assert Path(summary["manifest_paths"]["proxy_csv"]).exists()
    assert Path(summary["data_audit_md_path"]).exists()

    manifest = pd.read_parquet(summary["manifest_paths"]["parquet"])
    assert manifest["is_proxy"].all()
    assert list(manifest.columns) == MANIFEST_COLUMNS
    eval_df = manifest[manifest["split"].isin(EVAL_SPLITS)]
    assert (eval_df.groupby("content_hash")["split"].nunique() <= 1).all()
    assert (eval_df.groupby("group_id")["split"].nunique() <= 1).all()

    audit_rep = json.loads(Path(summary["audit_report_path"]).read_text(encoding="utf-8"))
    near_dups = audit_rep.get("near_duplicates", [])
    assert len(near_dups) > 0
    norm_paths = [str(fp).replace("\\", "/") for fp in eval_df["file_path"].tolist()]
    splits_col = eval_df["split"].tolist()
    for pair in near_dups:
        sa = {s for p, s in zip(norm_paths, splits_col) if p.endswith("/" + pair["file_a"]) or p == pair["file_a"]}
        sb = {s for p, s in zip(norm_paths, splits_col) if p.endswith("/" + pair["file_b"]) or p == pair["file_b"]}
        if sa and sb:
            assert len(sa | sb) == 1, f"Near-dup pair straddles splits: {pair} -> {sa | sb}"

    for required_split in ("train", "calib", "val_known", "test_known", "test_unknown", "test_noise"):
        assert summary["split_counts"].get(required_split, 0) > 0
