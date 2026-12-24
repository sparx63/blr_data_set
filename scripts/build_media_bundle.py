#!/usr/bin/env python3
"""Build a curated, licence-attributed dashboard media bundle (<= 40 MB) in media/.

Contains only files referenced by outputs/predictions.json & outputs/clusters.json:
- All cluster representatives and sample members
- Stratified top-priority & representative examples from all 4 states (known, potential_unknown, noise, ambiguous) + pairs
- Images resized to <= 512 px JPEG thumbnails & crops
- Audio trimmed to <= 5.0 s compressed OGG Vorbis
- Precomputed spectrogram PNG + compact JSON matrix
- media/ATTRIBUTION.csv listing source and licence for every bundled file
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config


def _provenance_for_row(rec: dict[str, Any], media_kind: str) -> tuple[str, str, str, str]:
    """Return (source, licence, url, attribution) honestly from path/record metadata."""
    aud = rec.get("audio") or {}
    img = rec.get("image") or {}
    fpath = str((aud if media_kind in {"audio", "spectrogram", "spectrogram_json"} else img).get("file") or "")
    low = fpath.lower()
    if "esc" in low or rec.get("obs_id", "").startswith("AUD_") or (aud and not img):
        return (
            "ESC-50 (Environmental Sound Classification)",
            "CC BY-NC 3.0 (Freesound CC0/CC-BY clips)",
            "https://github.com/karoldvl/ESC-50",
            "Karol J. Piczak / ESC-50 Freesound contributors",
        )
    return (
        "Caltech Camera Traps (LILA BC)",
        "CDLA-Permissive-1.0",
        "https://lila.science/datasets/caltech-camera-traps",
        "Beery et al. / NPS / USGS via LILA BC",
    )


def _save_resized_jpeg(src: Path, dst: Path, max_dim: int = 512, quality: int = 80) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=quality, optimize=True)
    return dst.stat().st_size


def _save_compressed_audio_and_spec(
    src_audio: Path,
    src_spec_png: Path | None,
    dst_ogg: Path,
    dst_mp3: Path,
    dst_spec_png: Path,
    dst_spec_json: Path,
    max_duration_s: float = 5.0,
) -> tuple[int, int, int, int]:
    """Trim audio <= 5s, write 22.05kHz mono OGG Vorbis + Safari-compatible MP3, plus spectrogram PNG & compact JSON."""
    y, sr = librosa.load(str(src_audio), sr=22050, mono=True, duration=max_duration_s)
    if len(y) == 0:
        y = np.zeros(22050, dtype=np.float32)

    dst_ogg.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_ogg), y, sr, format="OGG", subtype="VORBIS")

    # Generate secondary MP3 (64 kbps mono) for Safari / iOS browser compatibility
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(dst_ogg),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(dst_mp3),
            ],
            check=True,
        )
    else:
        sf.write(str(dst_mp3), y, sr, format="MP3")

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=48, n_fft=1024, hop_length=512, fmin=80, fmax=10000)
    db = librosa.power_to_db(mel, ref=np.max)
    # Downsample time axis <= 64 frames so JSON stays ~12 KB
    if db.shape[1] > 64:
        idx = np.linspace(0, db.shape[1] - 1, 64, dtype=int)
        db = db[:, idx]
    spec_payload = {
        "sample_rate_hz": int(sr),
        "duration_s": round(float(len(y) / sr), 3),
        "n_mels": int(db.shape[0]),
        "n_frames": int(db.shape[1]),
        "db_matrix": np.round(db, 1).tolist(),
    }
    dst_spec_json.parent.mkdir(parents=True, exist_ok=True)
    dst_spec_json.write_text(json.dumps(spec_payload), encoding="utf-8")

    if src_spec_png and src_spec_png.exists():
        _save_resized_jpeg(src_spec_png, dst_spec_png.with_suffix(".jpg"), max_dim=512, quality=80)
        # Keep PNG filename canonical if copied directly when <= 120 KB, else resize PNG cleanly
        dst_spec_png.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_spec_png) as sp_im:
            sp_rgb = sp_im.convert("RGB")
            sp_rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
            sp_rgb.save(dst_spec_png, format="PNG", optimize=True)
        if dst_spec_png.with_suffix(".jpg").exists():
            dst_spec_png.with_suffix(".jpg").unlink()
    else:
        # Render compact normalized PNG spectrogram directly from mel matrix
        norm = np.clip((db - db.min()) / max(1e-6, float(db.max() - db.min())), 0.0, 1.0)
        img_arr = np.flipud((norm * 255.0).astype(np.uint8))
        dst_spec_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_arr, mode="L").resize((384, 192), Image.Resampling.BILINEAR).save(
            dst_spec_png, optimize=True
        )

    return dst_ogg.stat().st_size, dst_mp3.stat().st_size, dst_spec_png.stat().st_size, dst_spec_json.stat().st_size


def _select_curated_obs(
    predictions: list[dict[str, Any]],
    clusters: dict[str, Any],
    per_state_limit: int = 10,
) -> list[tuple[dict[str, Any], str]]:
    """Select cluster reps, paired rows, and top-priority stratified examples from every state."""
    by_id = {str(r["obs_id"]): r for r in predictions}
    selected: dict[str, tuple[dict[str, Any], str]] = {}

    # 1. Cluster representatives & sample members from outputs/clusters.json
    for cl in clusters.get("clusters") or []:
        cid = cl.get("cluster_id")
        for oid in cl.get("representative_obs_ids") or []:
            if oid in by_id and oid not in selected:
                selected[oid] = (by_id[oid], f"cluster_rep:{cid}")
        for oid in (cl.get("sample_obs_ids") or [])[:4]:
            if oid in by_id and oid not in selected:
                selected[oid] = (by_id[oid], f"cluster_sample:{cid}")

    # 2. All multimodal / paired conflict & agreement examples
    for r in predictions:
        if r.get("audio") and r.get("image") and r["obs_id"] not in selected:
            selected[r["obs_id"]] = (r, f"multimodal_pair:{r['state']}")

    # 3. Stratified top-priority examples for all 4 states across both audio & image
    for st in ("potential_unknown", "ambiguous", "known", "noise"):
        for mod_key in ("audio", "image"):
            candidates = [
                r
                for r in predictions
                if r.get("state") == st and r.get(mod_key) is not None and r["obs_id"] not in selected
            ]
            candidates.sort(key=lambda r: float(r.get("investigation_priority", 0.0)), reverse=True)
            for r in candidates[: max(3, per_state_limit // 2)]:
                selected[r["obs_id"]] = (r, f"state_example:{st}:{mod_key}")

    return list(selected.values())


def build_media_bundle(
    config_path: str | Path = "configs/default.yaml",
    project_root: Path | None = None,
    max_bundle_mb: float = 38.0,
) -> dict[str, Any]:
    root = project_root or ROOT
    cfg_p = Path(config_path)
    load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))

    preds_path = root / "outputs" / "predictions.json"
    clusters_path = root / "outputs" / "clusters.json"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}; run pipeline first.")

    predictions = json.loads(preds_path.read_text(encoding="utf-8"))
    clusters = json.loads(clusters_path.read_text(encoding="utf-8")) if clusters_path.exists() else {"clusters": []}

    curated = _select_curated_obs(predictions, clusters)
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_bundle_mb * 1024 * 1024)

    attribution_rows: list[dict[str, Any]] = []
    total_bytes = 0
    bundled_obs_ids: set[str] = set()

    for rec, reason in curated:
        if total_bytes >= max_bytes:
            break
        oid = str(rec["obs_id"])
        st = str(rec.get("state") or "ambiguous")

        aud = rec.get("audio")
        if aud and aud.get("file"):
            src_a = root / str(aud["file"])
            if src_a.exists():
                spec_url = str(aud.get("spectrogram_url") or "")
                spec_cand = root / "outputs" / "spectrograms" / Path(spec_url).name if spec_url else None
                dst_ogg = media_dir / "audio" / f"{oid}.ogg"
                dst_mp3 = media_dir / "audio" / f"{oid}.mp3"
                dst_png = media_dir / "spectrogram" / f"{oid}.png"
                dst_js = media_dir / "spectrogram_json" / f"{oid}.json"
                b_ogg, b_mp3, b_png, b_js = _save_compressed_audio_and_spec(
                    src_a, spec_cand, dst_ogg, dst_mp3, dst_png, dst_js
                )
                clip_total = b_ogg + b_mp3 + b_png + b_js
                if total_bytes + clip_total <= max_bytes:
                    total_bytes += clip_total
                    bundled_obs_ids.add(oid)
                    src_name, lic, url, attr = _provenance_for_row(rec, "audio")
                    for kind, fp, sz in [
                        ("audio", dst_ogg, b_ogg),
                        ("audio", dst_mp3, b_mp3),
                        ("spectrogram", dst_png, b_png),
                        ("spectrogram_json", dst_js, b_js),
                    ]:
                        attribution_rows.append(
                            {
                                "obs_id": oid,
                                "bundle_path": fp.relative_to(media_dir).as_posix(),
                                "media_kind": kind,
                                "state": st,
                                "source": src_name,
                                "licence": lic,
                                "url": url,
                                "attribution": attr,
                                "bytes": sz,
                                "curated_reason": reason,
                            }
                        )
                else:
                    for fp in (dst_ogg, dst_mp3, dst_png, dst_js):
                        if fp.exists():
                            fp.unlink()

        img = rec.get("image")
        if img and img.get("file"):
            src_i = root / str(img["file"])
            if src_i.exists():
                dst_img = media_dir / "image" / f"{oid}.jpg"
                b_img = _save_resized_jpeg(src_i, dst_img, max_dim=512, quality=80)
                if total_bytes + b_img <= max_bytes:
                    total_bytes += b_img
                    bundled_obs_ids.add(oid)
                    src_name, lic, url, attr = _provenance_for_row(rec, "image")
                    attribution_rows.append(
                        {
                            "obs_id": oid,
                            "bundle_path": dst_img.relative_to(media_dir).as_posix(),
                            "media_kind": "image",
                            "state": st,
                            "source": src_name,
                            "licence": lic,
                            "url": url,
                            "attribution": attr,
                            "bytes": b_img,
                            "curated_reason": reason,
                        }
                    )
                elif dst_img.exists():
                    dst_img.unlink()

                crop_url = str(img.get("crop_url") or "")
                crop_src = root / "outputs" / "crops" / Path(crop_url).name if crop_url else None
                if crop_src and crop_src.exists():
                    dst_crop = media_dir / "crop" / f"{oid}.jpg"
                    b_crop = _save_resized_jpeg(crop_src, dst_crop, max_dim=512, quality=80)
                    if total_bytes + b_crop <= max_bytes:
                        total_bytes += b_crop
                        attribution_rows.append(
                            {
                                "obs_id": oid,
                                "bundle_path": dst_crop.relative_to(media_dir).as_posix(),
                                "media_kind": "crop",
                                "state": st,
                                "source": src_name,
                                "licence": lic,
                                "url": url,
                                "attribution": attr,
                                "bytes": b_crop,
                                "curated_reason": reason,
                            }
                        )
                    elif dst_crop.exists():
                        dst_crop.unlink()

    attr_df = pd.DataFrame(attribution_rows)
    attr_df.to_csv(media_dir / "ATTRIBUTION.csv", index=False)

    summary = {
        "media_dir": str(media_dir),
        "curated_observations": len(bundled_obs_ids),
        "total_files": len(attribution_rows),
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "max_budget_mb": max_bundle_mb,
        "by_kind": attr_df.groupby("media_kind").size().to_dict() if len(attr_df) > 0 else {},
        "by_state": attr_df.groupby("state")["obs_id"].nunique().to_dict() if len(attr_df) > 0 else {},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated <=40MB dashboard media bundle")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-mb", type=float, default=38.0)
    args = parser.parse_args()
    out = build_media_bundle(config_path=args.config, project_root=ROOT, max_bundle_mb=args.max_mb)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
