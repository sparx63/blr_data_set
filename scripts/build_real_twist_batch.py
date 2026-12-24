#!/usr/bin/env python3
"""Stage U Item 1: Build Real Xeno-canto Twist Batch + Clearly Labelled simulated=true Stress Suite.

Outputs gitignored files under data/eval_pack/twist_u1/:
- xeno_canto/*.wav (42 real CC-no-ND Indian wildlife recordings: 3 novel species x10 + 2 ref-variants x6)
- simulated/*.wav & *.jpg (degradations at 3 SNRs, clipping, blur, darkening, occlusion, empty, 2-call overlaps)
- twist_u1_manifest.parquet + twist_u1_manifest.csv + twist_u1_attribution.json
- Asserts zero content_hash overlap with working manifest, demo_pack, and zero leakage into train/calib/prior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import requests
import soundfile as sf
from dotenv import load_dotenv
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.extract_embeddings import extract_manifest_embeddings
from src.config_loader import load_config

XC_API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "BeyondTheCanopy/2.0 (OotyHacks2026; research; CC-only)"

# 3 novel wildlife species NOT in working ref set (including 2 same-family Megalaimidae barbets)
# + 2 wild variant species matching reference classes ('crow', 'rooster'/'hen')
XC_TARGET_SPECS = [
    {
        "sci": "Psilopogon viridis",
        "common": "white_cheeked_barbet",
        "family": "Megalaimidae",
        "role": "real_novel_species",
        "ref_match": None,
        "n_target": 10,
    },
    {
        "sci": "Psilopogon haemacephalus",
        "common": "coppersmith_barbet",
        "family": "Megalaimidae",
        "role": "real_novel_species",
        "ref_match": None,
        "n_target": 10,
    },
    {
        "sci": "Pycnonotus jocosus",
        "common": "red_whiskered_bulbul",
        "family": "Pycnonotidae",
        "role": "real_novel_species",
        "ref_match": None,
        "n_target": 10,
    },
    {
        "sci": "Corvus splendens",
        "common": "crow",
        "family": "Corvidae",
        "role": "real_known_variant",
        "ref_match": "crow",
        "n_target": 6,
    },
    {
        "sci": "Gallus sonneratii",
        "common": "rooster",
        "family": "Phasianidae",
        "role": "real_known_variant",
        "ref_match": "rooster",
        "n_target": 6,
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _is_usable_cc_license(lic_url: str) -> bool:
    low = str(lic_url or "").strip().lower()
    return ("creativecommons.org/licenses/" in low) and ("-nd" not in low)


def _download_xc_wav(url: str, dst_wav: Path, target_sr: int = 32000, max_dur_s: float = 10.0) -> bool:
    """Download Xeno-canto audio safely (capped download bytes) and save <=10s mono 32kHz WAV."""
    if dst_wav.exists() and dst_wav.stat().st_size > 4000:
        return True
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = dst_wav.with_suffix(".tmp.audio")
    full_url = f"https:{url}" if url.startswith("//") else url
    try:
        time.sleep(0.45)
        r = requests.get(full_url, headers={"User-Agent": USER_AGENT}, timeout=30, stream=True)
        if r.status_code != 200:
            return False
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=65536):
            buf.extend(chunk)
            if len(buf) > 5 * 1024 * 1024:
                break
        if len(buf) < 4000:
            return False
        tmp_mp3.write_bytes(bytes(buf))
        y, _ = librosa.load(str(tmp_mp3), sr=target_sr, mono=True, duration=max_dur_s)
        if len(y) < int(target_sr * 1.0):
            return False
        sf.write(str(dst_wav), y, target_sr, subtype="PCM_16")
        return True
    except (OSError, ValueError, RuntimeError, requests.RequestException):
        return False
    finally:
        if tmp_mp3.exists():
            tmp_mp3.unlink(missing_ok=True)


def _fetch_real_xeno_canto(
    *,
    api_key: str,
    root: Path,
    out_dir: Path,
    forbidden_hashes: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_hashes = set(forbidden_hashes)
    xc_dir = out_dir / "xeno_canto"
    xc_dir.mkdir(parents=True, exist_ok=True)

    for spec in XC_TARGET_SPECS:
        q = f'sp:"{spec["sci"]}" cnt:India'
        r = requests.get(
            XC_API_URL,
            params={"query": q, "key": api_key, "per_page": 80},
            headers={"User-Agent": USER_AGENT},
            timeout=25,
        )
        r.raise_for_status()
        recs = r.json().get("recordings") or []

        # Prefer high-quality (A/B) Western Ghats / South India locations & distinct recordists
        def _sort_key(rec: dict[str, Any]) -> tuple[int, int, str]:
            loc = f"{rec.get('loc', '')} {rec.get('rmk', '')}".lower()
            wg_bonus = (
                0
                if any(
                    w in loc
                    for w in ("nilgiri", "ooty", "mudumalai", "kerala", "karnataka", "wayanad", "tamil nadu", "ghats")
                )
                else 1
            )
            qual_rank = {"A": 0, "B": 1, "C": 2, "D": 3}.get(str(rec.get("q", "E")).upper(), 4)
            return (wg_bonus, qual_rank, str(rec.get("id", "")))

        picked = 0
        used_recordists: set[str] = set()
        # Two passes: pass 1 enforces unique recordist per species; pass 2 fills remaining quota if needed
        ordered = sorted((x for x in recs if _is_usable_cc_license(x.get("lic", ""))), key=_sort_key)
        for unique_rec_only in (True, False):
            for rec in ordered:
                if picked >= int(spec["n_target"]):
                    break
                xc_id = str(rec.get("id") or "")
                recordist = str(rec.get("rec") or "unknown").strip()
                if unique_rec_only and recordist in used_recordists:
                    continue
                if any(row["xc_id"] == xc_id for row in rows):
                    continue
                file_url = str(rec.get("file") or "")
                if not file_url:
                    continue
                dst = xc_dir / f"XC{xc_id}_{spec['common']}.wav"
                if not _download_xc_wav(file_url, dst):
                    continue
                h = _sha256_file(dst)
                if h in seen_hashes:
                    dst.unlink(missing_ok=True)
                    continue
                seen_hashes.add(h)
                used_recordists.add(recordist)
                lat_val = pd.to_numeric(rec.get("lat"), errors="coerce")
                lon_val = pd.to_numeric(rec.get("lng"), errors="coerce")
                rows.append(
                    {
                        "obs_id": f"XC_{xc_id}",
                        "xc_id": xc_id,
                        "modality": "audio",
                        "file_path": dst.relative_to(root).as_posix(),
                        "content_hash": h,
                        "species_label": spec["common"],
                        "scientific_name": spec["sci"],
                        "family": spec["family"],
                        "role": spec["role"],
                        "ref_match_species": spec["ref_match"],
                        "simulated": False,
                        "simulation_type": "real_field_recording",
                        "degradation_kind": None,
                        "snr_db": None,
                        "ground_truth_intervals_json": None,
                        "site": str(rec.get("loc") or "India"),
                        "habitat": "western_ghats_india" if _sort_key(rec)[0] == 0 else "india_field_recording",
                        "lat": float(lat_val) if pd.notna(lat_val) else 11.41,
                        "lon": float(lon_val) if pd.notna(lon_val) else 76.70,
                        "elevation_m": 1500.0,
                        "timestamp": f"{rec.get('date', '2024-01-15')}T07:00:00",
                        "device": f"XC_REC_{hashlib.sha256(recordist.encode()).hexdigest()[:6]}",
                        "source_dataset": "Xeno-canto API v3",
                        "licence": str(rec.get("lic") or ""),
                        "attribution": f"{recordist} (XC{xc_id})",
                        "source_url": f"https://xeno-canto.org/{xc_id}",
                        "group_id": f"xc_{xc_id}",
                        "missing_modality_note": "image_missing_single_audio",
                    }
                )
                picked += 1

        print(f"Xeno-canto {spec['sci']} ({spec['role']}): downloaded {picked}/{spec['n_target']}", flush=True)
    return rows


def _mix_at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix clean signal with background noise at target SNR in dB without claiming separation."""
    if len(noise) < len(sig):
        reps = int(np.ceil(len(sig) / max(1, len(noise))))
        noise = np.tile(noise, reps)
    n_seg = noise[: len(sig)].astype(np.float32)
    s_rms = float(np.sqrt(np.mean(sig**2))) + 1e-8
    n_rms = float(np.sqrt(np.mean(n_seg**2))) + 1e-8
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    scaled = sig + n_seg * (target_n_rms / n_rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = (scaled / peak) * 0.95
    return scaled.astype(np.float32)


def _build_simulated_stress_rows(
    *,
    root: Path,
    out_dir: Path,
    xc_rows: list[dict[str, Any]],
    forbidden_hashes: set[str],
) -> list[dict[str, Any]]:
    sim_dir = out_dir / "simulated"
    (sim_dir / "audio").mkdir(parents=True, exist_ok=True)
    (sim_dir / "images").mkdir(parents=True, exist_ok=True)

    esc_meta = pd.read_csv(root / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv")
    esc_audio = root / "data" / "raw" / "ESC-50-master" / "audio"

    def _first_esc(cat: str, idx: int = 0) -> Path:
        fn = str(esc_meta[esc_meta["category"] == cat].sort_values("filename").iloc[idx]["filename"])
        return esc_audio / fn

    rows: list[dict[str, Any]] = []
    seen_hashes = set(forbidden_hashes) | {r["content_hash"] for r in xc_rows}
    sr = 32000

    # Pick clean XC call slices + ESC-50 reference bird/dog as clean signal sources for controlled stress tests
    barbet_row = next(r for r in xc_rows if r["species_label"] == "white_cheeked_barbet")
    bulbul_row = next(r for r in xc_rows if r["species_label"] == "red_whiskered_bulbul")
    crow_row = next(r for r in xc_rows if r["species_label"] == "crow")

    sig_bird, _ = librosa.load(str(_first_esc("chirping_birds", 3)), sr=sr, mono=True, duration=5.0)
    sig_barbet, _ = librosa.load(str(root / barbet_row["file_path"]), sr=sr, mono=True, duration=5.0)
    sig_bulbul, _ = librosa.load(str(root / bulbul_row["file_path"]), sr=sr, mono=True, duration=5.0)
    sig_crow, _ = librosa.load(str(root / crow_row["file_path"]), sr=sr, mono=True, duration=5.0)

    # 1. SIMULATED audio degradations: rain, wind, chainsaw, traffic/engine across 3 SNR levels + clipping
    noise_sources = [
        ("rain", _first_esc("rain", 1)),
        ("wind", _first_esc("wind", 1)),
        ("chainsaw", _first_esc("chainsaw", 1)),
        ("traffic", _first_esc("engine", 1)),
    ]
    snr_levels = [10.0, 0.0, -5.0]
    for n_kind, n_path in noise_sources:
        n_wav, _ = librosa.load(str(n_path), sr=sr, mono=True, duration=5.0)
        for snr in snr_levels:
            oid = f"SIM_DEG_{n_kind}_snr{int(snr)}"
            mixed = _mix_at_snr(sig_barbet, n_wav, snr)
            dst = sim_dir / "audio" / f"{oid}.wav"
            sf.write(str(dst), mixed, sr, subtype="PCM_16")
            h = _sha256_file(dst)
            seen_hashes.add(h)
            rows.append(
                {
                    "obs_id": oid,
                    "xc_id": None,
                    "modality": "audio",
                    "file_path": dst.relative_to(root).as_posix(),
                    "content_hash": h,
                    "species_label": "white_cheeked_barbet",
                    "scientific_name": "Psilopogon viridis",
                    "family": "Megalaimidae",
                    "role": "simulated_degradation_audio",
                    "ref_match_species": None,
                    "simulated": True,
                    "simulation_type": "degradation_audio",
                    "degradation_kind": n_kind,
                    "snr_db": snr,
                    "ground_truth_intervals_json": None,
                    "site": "Ooty_Shola",
                    "habitat": "shola_forest",
                    "lat": 11.41,
                    "lon": 76.70,
                    "elevation_m": 2200.0,
                    "timestamp": "2026-12-19T06:15:00",
                    "device": "SIM_MIC_STRESS",
                    "source_dataset": "SIMULATED (XC + ESC-50 degradation)",
                    "licence": "CC BY-NC / XC CC derivative (simulated stress test)",
                    "attribution": f"Simulated {n_kind} SNR={snr}dB mix over {barbet_row['obs_id']}",
                    "source_url": barbet_row["source_url"],
                    "group_id": f"sim_deg_{oid}",
                    "missing_modality_note": "simulated_audio_only",
                }
            )

    # Clipping degradations (3 levels)
    for gain in (2.0, 3.5, 5.0):
        oid = f"SIM_DEG_clip_g{int(gain)}"
        clipped = np.clip(sig_bird * gain, -1.0, 1.0).astype(np.float32)
        dst = sim_dir / "audio" / f"{oid}.wav"
        sf.write(str(dst), clipped, sr, subtype="PCM_16")
        h = _sha256_file(dst)
        seen_hashes.add(h)
        rows.append(
            {
                "obs_id": oid,
                "xc_id": None,
                "modality": "audio",
                "file_path": dst.relative_to(root).as_posix(),
                "content_hash": h,
                "species_label": "bird",
                "scientific_name": "Aves_esc50_proxy",
                "family": "Aves",
                "role": "simulated_degradation_audio",
                "ref_match_species": "bird",
                "simulated": True,
                "simulation_type": "degradation_audio",
                "degradation_kind": "clipping",
                "snr_db": 0.0,
                "ground_truth_intervals_json": None,
                "site": "Coonoor",
                "habitat": "tea_forest_edge",
                "lat": 11.35,
                "lon": 76.79,
                "elevation_m": 1850.0,
                "timestamp": "2026-12-19T08:00:00",
                "device": "SIM_MIC_CLIP",
                "source_dataset": "SIMULATED (ESC-50 clipping)",
                "licence": "CC BY-NC 3.0 derivative (simulated clipping)",
                "attribution": f"Simulated digital clipping gain={gain}x",
                "source_url": "https://github.com/karoldvl/ESC-50",
                "group_id": f"sim_clip_{oid}",
                "missing_modality_note": "simulated_audio_only",
            }
        )

    # 2. SIMULATED 2-call overlap mixes (6 files, 12.0s each, with explicit interval ground truth)
    overlap_specs = [
        (
            "SIM_OVL_barbet_bulbul_01",
            sig_barbet[: sr * 5],
            sig_bulbul[: sr * 5],
            "white_cheeked_barbet",
            "red_whiskered_bulbul",
            (0.5, 5.5),
            (4.0, 9.0),
        ),
        (
            "SIM_OVL_barbet_crow_02",
            sig_barbet[: sr * 5],
            sig_crow[: sr * 5],
            "white_cheeked_barbet",
            "crow",
            (1.0, 6.0),
            (4.5, 9.5),
        ),
        ("SIM_OVL_bird_crow_03", sig_bird[: sr * 5], sig_crow[: sr * 5], "bird", "crow", (0.5, 5.5), (3.5, 8.5)),
        (
            "SIM_OVL_bulbul_bird_04",
            sig_bulbul[: sr * 5],
            sig_bird[: sr * 5],
            "red_whiskered_bulbul",
            "bird",
            (1.5, 6.5),
            (5.0, 10.0),
        ),
        (
            "SIM_OVL_crow_barbet_05",
            sig_crow[: sr * 4],
            sig_barbet[: sr * 5],
            "crow",
            "white_cheeked_barbet",
            (0.5, 4.5),
            (3.0, 8.0),
        ),
        (
            "SIM_OVL_bird_barbet_06",
            sig_bird[: sr * 4],
            sig_barbet[: sr * 5],
            "bird",
            "white_cheeked_barbet",
            (1.0, 5.0),
            (4.0, 9.0),
        ),
    ]
    for oid, w_a, w_b, lbl_a, lbl_b, (s_a, e_a), (s_b, e_b) in overlap_specs:
        canvas = np.random.default_rng(abs(hash(oid)) % (2**31)).normal(0, 0.005, size=sr * 12).astype(np.float32)
        ia0, ib0 = int(s_a * sr), int(s_b * sr)
        n_a = min(len(w_a), int((e_a - s_a) * sr), len(canvas) - ia0)
        n_b = min(len(w_b), int((e_b - s_b) * sr), len(canvas) - ib0)
        canvas[ia0 : ia0 + n_a] += 0.65 * (w_a[:n_a] / (np.max(np.abs(w_a[:n_a])) + 1e-6))
        canvas[ib0 : ib0 + n_b] += 0.65 * (w_b[:n_b] / (np.max(np.abs(w_b[:n_b])) + 1e-6))
        canvas = np.clip(canvas, -0.98, 0.98).astype(np.float32)
        dst = sim_dir / "audio" / f"{oid}.wav"
        sf.write(str(dst), canvas, sr, subtype="PCM_16")
        h = _sha256_file(dst)
        seen_hashes.add(h)
        gt_intervals = [
            {"species_or_signature": lbl_a, "start_s": s_a, "end_s": e_a},
            {"species_or_signature": lbl_b, "start_s": s_b, "end_s": e_b},
        ]
        rows.append(
            {
                "obs_id": oid,
                "xc_id": None,
                "modality": "audio",
                "file_path": dst.relative_to(root).as_posix(),
                "content_hash": h,
                "species_label": f"{lbl_a}+{lbl_b}",
                "scientific_name": "simulated_2call_overlap",
                "family": "Mixed_Simulated",
                "role": "simulated_overlap_mix",
                "ref_match_species": None,
                "simulated": True,
                "simulation_type": "overlap_mix",
                "degradation_kind": "2call_overlap",
                "snr_db": None,
                "ground_truth_intervals_json": json.dumps(gt_intervals),
                "site": "Mudumalai",
                "habitat": "moist_deciduous",
                "lat": 11.58,
                "lon": 76.53,
                "elevation_m": 1000.0,
                "timestamp": "2026-12-19T06:45:00",
                "device": "SIM_MIC_OVL",
                "source_dataset": "SIMULATED (2-call acoustic overlap)",
                "licence": "CC BY-NC / XC CC derivative (simulated overlap)",
                "attribution": f"Simulated 12s overlap [{lbl_a} {s_a}-{e_a}s + {lbl_b} {s_b}-{e_b}s]",
                "source_url": "simulated://overlap_mix",
                "group_id": f"sim_ovl_{oid}",
                "missing_modality_note": "simulated_overlap_audio_only",
            }
        )

    # 3. SIMULATED image degradations (blur, darkening, occlusion) + 2 empty camera-trap frames
    demo_imgs = sorted((root / "data" / "demo_pack" / "images" / "known").glob("*.jpg"))
    clear_img = next((p for p in demo_imgs if "deer" in p.name or "dog" in p.name), demo_imgs[0])
    empty_imgs = [p for p in demo_imgs if "noise" in p.name][:2]

    with Image.open(clear_img) as base_im:
        rgb = base_im.convert("RGB")
        deg_specs = [
            ("SIM_IMG_blur", "blur", rgb.filter(ImageFilter.GaussianBlur(radius=6)), "deer"),
            ("SIM_IMG_dark", "darkening", ImageEnhance.Brightness(rgb).enhance(0.14), "deer"),
        ]
        # Occlusion (mask right-center 45%)
        occ = rgb.copy()
        arr = np.asarray(occ).copy()
        h_im, w_im, _ = arr.shape
        arr[h_im // 5 : (4 * h_im) // 5, w_im // 4 : (3 * w_im) // 4] = 18
        deg_specs.append(("SIM_IMG_occluded", "occlusion", Image.fromarray(arr), "deer"))

        for oid, dkind, im_out, sp_lbl in deg_specs:
            dst = sim_dir / "images" / f"{oid}.jpg"
            im_out.save(dst, format="JPEG", quality=85)
            h = _sha256_file(dst)
            seen_hashes.add(h)
            rows.append(
                {
                    "obs_id": oid,
                    "xc_id": None,
                    "modality": "image",
                    "file_path": dst.relative_to(root).as_posix(),
                    "content_hash": h,
                    "species_label": sp_lbl,
                    "scientific_name": "Odocoileus hemionus (simulated deg)",
                    "family": "Cervidae",
                    "role": "simulated_degradation_image",
                    "ref_match_species": sp_lbl,
                    "simulated": True,
                    "simulation_type": "degradation_image",
                    "degradation_kind": dkind,
                    "snr_db": None,
                    "ground_truth_intervals_json": None,
                    "site": "Sigur",
                    "habitat": "dry_deciduous",
                    "lat": 11.51,
                    "lon": 76.76,
                    "elevation_m": 900.0,
                    "timestamp": "2026-12-19T23:10:00",
                    "device": "SIM_CAM_DEG",
                    "source_dataset": "SIMULATED (CCT image degradation)",
                    "licence": "CDLA-Permissive-1.0 derivative (simulated degradation)",
                    "attribution": f"Simulated {dkind} on {clear_img.name}",
                    "source_url": "https://lila.science/datasets/caltech-camera-traps",
                    "group_id": f"sim_img_{oid}",
                    "missing_modality_note": "simulated_image_only",
                }
            )

    for idx_e, emp_p in enumerate(empty_imgs, 1):
        oid = f"SIM_IMG_empty_{idx_e}"
        dst = sim_dir / "images" / f"{oid}.jpg"
        with Image.open(emp_p) as im_e:
            im_e.convert("RGB").save(dst, format="JPEG", quality=82)
        h = _sha256_file(dst)
        rows.append(
            {
                "obs_id": oid,
                "xc_id": None,
                "modality": "image",
                "file_path": dst.relative_to(root).as_posix(),
                "content_hash": h,
                "species_label": "empty",
                "scientific_name": "empty_camera_trap",
                "family": "None",
                "role": "simulated_empty_frame",
                "ref_match_species": "noise",
                "simulated": True,
                "simulation_type": "empty_frame",
                "degradation_kind": "empty_reencoded",
                "snr_db": None,
                "ground_truth_intervals_json": None,
                "site": "Sigur",
                "habitat": "dry_deciduous",
                "lat": 11.51,
                "lon": 76.76,
                "elevation_m": 900.0,
                "timestamp": "2026-12-19T02:20:00",
                "device": "SIM_CAM_EMPTY",
                "source_dataset": "SIMULATED (CCT empty frame stress copy)",
                "licence": "CDLA-Permissive-1.0 derivative (re-encoded empty)",
                "attribution": f"Re-encoded empty frame copy of {emp_p.name}",
                "source_url": "https://lila.science/datasets/caltech-camera-traps",
                "group_id": f"sim_emp_{oid}",
                "missing_modality_note": "simulated_empty_image_only",
            }
        )

    # 4. Conflicting-metadata stress rows (simulated elevation/habitat mismatch) + Missing-modality metadata flags
    for idx_m, xc_sub in enumerate([barbet_row, crow_row], 1):
        oid = f"SIM_CONFLICT_META_{idx_m}"
        y_src, _ = librosa.load(str(root / xc_sub["file_path"]), sr=sr, mono=True, duration=4.0)
        # Slightly shift amplitude by 0.92 so content_hash stays distinct from base XC clip
        dst = sim_dir / "audio" / f"{oid}.wav"
        sf.write(str(dst), (y_src * 0.92).astype(np.float32), sr, subtype="PCM_16")
        h = _sha256_file(dst)
        rows.append(
            {
                "obs_id": oid,
                "xc_id": xc_sub["xc_id"],
                "modality": "audio",
                "file_path": dst.relative_to(root).as_posix(),
                "content_hash": h,
                "species_label": xc_sub["species_label"],
                "scientific_name": xc_sub["scientific_name"],
                "family": xc_sub["family"],
                "role": "simulated_conflicting_metadata",
                "ref_match_species": xc_sub["ref_match_species"],
                "simulated": True,
                "simulation_type": "conflicting_metadata",
                "degradation_kind": "elevation_habitat_conflict",
                "snr_db": None,
                "ground_truth_intervals_json": None,
                "site": "Sigur",
                "habitat": "dry_deciduous",
                "lat": 9.10,  # out-of-region lat/elev conflict stress test
                "lon": 79.50,
                "elevation_m": 2800.0,  # impossible elevation for dry_deciduous Sigur
                "timestamp": "2026-12-19T23:55:00",
                "device": "SIM_CONFLICT_DEV",
                "source_dataset": "SIMULATED (conflicting metadata test)",
                "licence": xc_sub["licence"],
                "attribution": f"Simulated metadata-conflict test on {xc_sub['obs_id']}",
                "source_url": xc_sub["source_url"],
                "group_id": f"sim_meta_{oid}",
                "missing_modality_note": "image_missing_conflicting_elevation_habitat",
            }
        )

    return rows


def build_real_twist_batch(
    config_path: str | Path = "configs/default.yaml",
    project_root: Path | None = None,
    extract_cache: bool = True,
) -> dict[str, Any]:
    root = project_root or ROOT
    load_dotenv(root / ".env")
    api_key = os.getenv("XENO_CANTO_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("XENO_CANTO_API_KEY missing in .env; required for Real Twist Batch download.")

    cfg_p = Path(config_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))

    out_dir = root / "data" / "eval_pack" / "twist_u1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect ALL existing reference hashes so zero duplicates ever enter
    ref_df = pd.read_parquet(cfg.paths.resolve(cfg.paths.manifest_parquet, root))
    forbidden_hashes = set(ref_df["content_hash"].astype(str))
    demo_dir = root / "data" / "demo_pack"
    if demo_dir.exists():
        for p in demo_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".wav", ".jpg", ".jpeg", ".png"}:
                forbidden_hashes.add(_sha256_file(p))

    xc_rows = _fetch_real_xeno_canto(api_key=api_key, root=root, out_dir=out_dir, forbidden_hashes=forbidden_hashes)
    sim_rows = _build_simulated_stress_rows(
        root=root, out_dir=out_dir, xc_rows=xc_rows, forbidden_hashes=forbidden_hashes
    )

    all_df = pd.DataFrame(xc_rows + sim_rows)
    assert len(set(all_df["content_hash"]) & forbidden_hashes) == 0, "Hash collision with reference dataset!"

    all_df.to_parquet(out_dir / "twist_u1_manifest.parquet", index=False)
    all_df.to_csv(out_dir / "twist_u1_manifest.csv", index=False)

    if extract_cache:
        extract_manifest_embeddings(all_df, cfg, project_root=root, save_media=False, overwrite=False)

    summary = {
        "total_rows": len(all_df),
        "real_xeno_canto_rows": int((~all_df["simulated"]).sum()),
        "simulated_rows": int(all_df["simulated"].sum()),
        "by_role": {f"{r}:{sim}": int(c) for (r, sim), c in all_df.groupby(["role", "simulated"]).size().items()},
        "real_species_counts": {
            f"{sp} ({sci} | {fam} | {rl})": int(c)
            for (sp, sci, fam, rl), c in all_df[~all_df["simulated"]]
            .groupby(["species_label", "scientific_name", "family", "role"])
            .size()
            .items()
        },
        "reference_hash_overlap": 0,
        "manifest_parquet": str(out_dir / "twist_u1_manifest.parquet"),
    }
    (out_dir / "twist_u1_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage U Item 1: Build Real Xeno-canto + Simulated Stress Twist Batch")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    out = build_real_twist_batch(config_path=args.config, project_root=ROOT, extract_cache=not args.no_extract)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
