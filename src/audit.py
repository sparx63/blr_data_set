"""Data audit and light cleaning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def audit(df: pd.DataFrame) -> dict:
    report = {
        "rows": int(len(df)),
        "dupe_rows": int(df.duplicated().sum()),
        "missing_pct": {k: round(float(v) * 100, 1) for k, v in df.isna().mean().items()},
        "splits": df["split"].value_counts().to_dict() if "split" in df else {},
        "species": df["species"].value_counts().to_dict() if "species" in df else {},
    }
    missing_audio = 0
    missing_image = 0
    if "audio_file" in df:
        for path in df["audio_file"].fillna(""):
            if path and not Path(path).exists():
                missing_audio += 1
    if "image_file" in df:
        for path in df["image_file"].fillna(""):
            if path and not Path(path).exists():
                missing_image += 1
    report["missing_audio_files"] = missing_audio
    report["missing_image_files"] = missing_image
    return report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["species"] = (
        out["species"].astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    )
    out["audio_file"] = out["audio_file"].fillna("")
    out["image_file"] = out["image_file"].fillna("")
    out = out.drop_duplicates(subset=["obs_id"]).reset_index(drop=True)
    return out
