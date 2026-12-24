#!/usr/bin/env python3
"""Build gitignored Stage 5A Evaluation Pack (data/eval_pack/) from ESC-50, LILA BC CCT, and Nilgiris CC APIs.

Features:
- Excludes all content_hashes present in data/demo_pack/ (zero pack-to-pack overlap).
- Group-level base splits (ESC-50 by Freesound src_file; CCT by seq_id/location) with zero hash leakage.
- At least 30 test samples per modality across known, withheld-unknown sets (4+ sets), and noise.
- Nilgiris Western Ghats CC-licensed extension via iNaturalist API v1 (no key required; Xeno-canto v3 skipped).
- Strictly labels citizen-science photos as is_camera_trap=False / image_style='naturalist_field_photo'.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config

LILA_CCT_BLOB_BASE = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images"
INAT_API = "https://api.inaturalist.org/v1/observations"
USER_AGENT = "BeyondTheCanopy/0.1 (OotyHacks2026; free-open-cc-research)"
ALLOWED_INAT_LICENSES = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa"}

ESC50_ANIMAL_SPECIES = {
    "dog": "dog",
    "rooster": "rooster",
    "pig": "pig",
    "cow": "cow",
    "frog": "frog",
    "cat": "cat",
    "hen": "hen",
    "insects": "insects",
    "sheep": "sheep",
    "crow": "crow",
    "chirping_birds": "bird",
}

ESC50_NOISE_CATS = [
    "rain",
    "wind",
    "chainsaw",
    "engine",
    "thunderstorm",
    "crackling_fire",
    "helicopter",
    "siren",
    "train",
    "sea_waves",
    "pouring_water",
]

CCT_ANIMAL_CLASSES = [
    "coyote",
    "deer",
    "rabbit",
    "opossum",
    "raccoon",
    "bird",
    "bobcat",
    "dog",
    "squirrel",
    "cat",
    "skunk",
    "fox",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _demo_pack_hashes(project_root: Path) -> set[str]:
    demo_dir = project_root / "data" / "demo_pack"
    if not demo_dir.exists():
        return set()
    return {
        _sha256_file(p)
        for p in demo_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".jpg", ".jpeg", ".png"}
    }


def _assign_group_splits_within_class(
    groups: list[str],
    seed: int,
    ratios: tuple[float, float, float, float] = (0.35, 0.17, 0.16, 0.32),
) -> dict[str, str]:
    """Deterministically assign groups to (train, calib, val_known, test_known) preserving >=1 group per split."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    perm = list(rng.permutation(uniq))
    n = len(perm)
    if n < 4:
        split_names = ["train", "calib", "val_known", "test_known"]
        return {str(g): split_names[i % 4] for i, g in enumerate(perm)}

    n_train = max(1, round(n * ratios[0]))
    n_calib = max(1, round(n * ratios[1]))
    n_val = max(1, round(n * ratios[2]))
    if n_train + n_calib + n_val >= n:
        n_train = max(1, n - 3)
        n_calib, n_val = 1, 1

    mapping: dict[str, str] = {}
    for i, g in enumerate(perm):
        if i < n_train:
            mapping[str(g)] = "train"
        elif i < n_train + n_calib:
            mapping[str(g)] = "calib"
        elif i < n_train + n_calib + n_val:
            mapping[str(g)] = "val_known"
        else:
            mapping[str(g)] = "test_known"
    return mapping


def _build_esc50_rows(
    project_root: Path,
    eval_audio_dir: Path,
    demo_hashes: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    esc_meta = project_root / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
    esc_audio = project_root / "data" / "raw" / "ESC-50-master" / "audio"
    df = pd.read_csv(esc_meta)

    rows: list[dict[str, Any]] = []
    seen_hashes = set(demo_hashes)

    # Animal classes (all 11 ESC-50 animal categories, ~35-40 clips each after demo exclusion)
    for idx, (raw_cat, canonical) in enumerate(sorted(ESC50_ANIMAL_SPECIES.items())):
        sub = df[df["category"] == raw_cat].sort_values("filename")
        valid_items: list[tuple[pd.Series, str]] = []
        for _, r in sub.iterrows():
            src = esc_audio / str(r["filename"])
            if not src.exists():
                continue
            h = _sha256_file(src)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            valid_items.append((r, h))

        group_map = _assign_group_splits_within_class(
            [str(r["src_file"]) for r, _ in valid_items],
            seed=seed + 100 + idx,
        )
        for r, h in valid_items:
            src = esc_audio / str(r["filename"])
            dst = eval_audio_dir / "esc50" / str(r["filename"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            src_group = f"esc50_src_{r['src_file']}"
            rows.append(
                {
                    "obs_id": f"eval_aud_{r['filename'][:-4]}",
                    "modality": "audio",
                    "file_path": dst.relative_to(project_root).as_posix(),
                    "content_hash": h,
                    "species_label": canonical,
                    "is_animal": True,
                    "is_labelled": True,
                    "is_camera_trap": False,
                    "image_style": "audio_clip",
                    "split": group_map[str(r["src_file"])],
                    "group_id": src_group,
                    "site": "proxy_esc50",
                    "habitat": "proxy_environmental_audio",
                    "elevation_m": np.nan,
                    "timestamp": None,
                    "device": "esc50_mic",
                    "source_dataset": "ESC-50_proxy",
                    "licence": "CC BY-NC 3.0 (Freesound CC0/CC-BY clips)",
                    "source_url": "https://github.com/karoldvl/ESC-50",
                    "attribution": f"ESC-50 Freesound src_file={r['src_file']}",
                    "is_nilgiris_extension": False,
                    "proxy_data": True,
                }
            )

    # Noise clips (11 categories x 11 = 121 clips, split ~50/50 train+calib vs test_noise)
    noise_candidates = df[df["category"].isin(ESC50_NOISE_CATS)].sort_values(["category", "filename"])
    rng = np.random.default_rng(seed + 999)
    chosen_noise: list[tuple[pd.Series, str]] = []
    for cat in ESC50_NOISE_CATS:
        sub = noise_candidates[noise_candidates["category"] == cat]
        count = 0
        for _, r in sub.iterrows():
            src = esc_audio / str(r["filename"])
            if not src.exists():
                continue
            h = _sha256_file(src)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            chosen_noise.append((r, h))
            count += 1
            if count >= 11:
                break

    noise_groups = sorted({str(r["src_file"]) for r, _ in chosen_noise})
    noise_perm = list(rng.permutation(noise_groups))
    n_test_grp = max(1, round(len(noise_perm) * 0.48))
    test_noise_groups = set(noise_perm[:n_test_grp])
    calib_noise_groups = set(noise_perm[n_test_grp : n_test_grp + max(1, len(noise_perm) // 4)])

    for r, h in chosen_noise:
        src = esc_audio / str(r["filename"])
        dst = eval_audio_dir / "esc50_noise" / str(r["filename"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        g = str(r["src_file"])
        sp = "test_noise" if g in test_noise_groups else ("calib" if g in calib_noise_groups else "train")
        rows.append(
            {
                "obs_id": f"eval_aud_noise_{r['filename'][:-4]}",
                "modality": "audio",
                "file_path": dst.relative_to(project_root).as_posix(),
                "content_hash": h,
                "species_label": "noise",
                "is_animal": False,
                "is_labelled": True,
                "is_camera_trap": False,
                "image_style": "audio_clip",
                "split": sp,
                "group_id": f"esc50_src_{g}",
                "site": "proxy_esc50",
                "habitat": "proxy_environmental_noise",
                "elevation_m": np.nan,
                "timestamp": None,
                "device": "esc50_mic",
                "source_dataset": "ESC-50_proxy",
                "licence": "CC BY-NC 3.0",
                "source_url": "https://github.com/karoldvl/ESC-50",
                "attribution": f"ESC-50 noise={r['category']} src_file={g}",
                "is_nilgiris_extension": False,
                "proxy_data": True,
            }
        )
    return rows


def _download_one(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 512:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=25)
            if r.status_code == 200 and len(r.content) > 512:
                dst.write_bytes(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(0.5 * (attempt + 1))
    return False


def _build_cct_rows(
    project_root: Path,
    eval_img_dir: Path,
    demo_hashes: set[str],
    seed: int,
    per_class: int = 40,
    noise_empty: int = 60,
    noise_car: int = 16,
) -> list[dict[str, Any]]:
    meta_path = project_root / "data" / "raw" / "cct_meta" / "caltech_images_20210113.json"
    with meta_path.open("r", encoding="utf-8") as f:
        cct = json.load(f)

    cat_map = {c["id"]: str(c["name"]).lower() for c in cct["categories"]}
    img_map = {i["id"]: i for i in cct["images"]}

    # Index already-downloaded CCT working images by filename -> path so we avoid redundant transfers
    existing_by_name: dict[str, Path] = {}
    working_imgs = project_root / "data" / "raw" / "working" / "images"
    if working_imgs.exists():
        for p in working_imgs.glob("*.jpg"):
            existing_by_name[p.name] = p

    # Build single-species clean image records per category, 1 frame per distinct seq_id
    by_cat: dict[str, list[dict[str, Any]]] = {}
    seen_img_ids: set[str] = set()
    img_labels: dict[str, set[str]] = {}
    for a in cct["annotations"]:
        img_id = str(a["image_id"])
        img_labels.setdefault(img_id, set()).add(cat_map[a["category_id"]])

    rng = np.random.default_rng(seed + 2026)
    for img_id, im in img_map.items():
        labels = img_labels.get(img_id, set())
        if len(labels) != 1:
            continue  # avoid multi-label ambiguity in proof splits
        lbl = next(iter(labels))
        if lbl not in set(CCT_ANIMAL_CLASSES) | {"empty", "car"}:
            continue
        if img_id in seen_img_ids:
            continue
        seen_img_ids.add(img_id)
        by_cat.setdefault(lbl, []).append(im)

    selected_specs: list[tuple[str, dict[str, Any], bool]] = []
    used_seqs: set[str] = set()

    def _pick_distinct(label: str, n_target: int, is_animal: bool) -> None:
        pool = by_cat.get(label, [])
        # Prefer already local frames first (if not in demo_hashes), then deterministic shuffle of distinct seq_ids
        local_hits = [im for im in pool if Path(str(im["file_name"])).name in existing_by_name]
        remote_hits = [im for im in pool if Path(str(im["file_name"])).name not in existing_by_name]
        if remote_hits:
            idx_perm = rng.permutation(len(remote_hits))
            remote_hits = [remote_hits[i] for i in idx_perm]
        ordered = local_hits + remote_hits

        picked = 0
        for im in ordered:
            seq_key = str(im.get("seq_id") or im["id"])
            if seq_key in used_seqs:
                continue
            fname = Path(str(im["file_name"])).name
            if fname in existing_by_name and _sha256_file(existing_by_name[fname]) in demo_hashes:
                continue
            used_seqs.add(seq_key)
            selected_specs.append((label, im, is_animal))
            picked += 1
            if picked >= n_target:
                break

    for cls in CCT_ANIMAL_CLASSES:
        _pick_distinct(cls, per_class, True)
    _pick_distinct("empty", noise_empty, False)
    _pick_distinct("car", noise_car, False)

    # Ensure every file exists in eval_img_dir/cct/
    download_jobs: list[tuple[str, Path]] = []
    local_paths: dict[str, Path] = {}
    for lbl, im, _ in selected_specs:
        rel_fn = str(im["file_name"]).replace("\\", "/")
        fname = Path(rel_fn).name
        dst = eval_img_dir / "cct" / f"{lbl}_{fname}"
        local_paths[str(im["id"])] = dst
        if dst.exists() and dst.stat().st_size > 512:
            continue
        if fname in existing_by_name:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(existing_by_name[fname], dst)
        else:
            download_jobs.append((f"{LILA_CCT_BLOB_BASE}/{rel_fn}", dst))

    if download_jobs:
        print(f"Downloading {len(download_jobs)} LILA BC CCT camera-trap images...", flush=True)
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_download_one, u, p) for u, p in download_jobs]
            for f in as_completed(futs):
                f.result()

    # Hash dedup & group splits by location/seq_id
    rows: list[dict[str, Any]] = []
    seen_hashes = set(demo_hashes)
    valid_per_cls: dict[str, list[tuple[dict[str, Any], Path, str, bool]]] = {}
    for lbl, im, is_animal in selected_specs:
        p = local_paths[str(im["id"])]
        if not p.exists() or p.stat().st_size <= 512:
            continue
        h = _sha256_file(p)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        valid_per_cls.setdefault(lbl, []).append((im, p, h, is_animal))

    for idx, (lbl, items) in enumerate(sorted(valid_per_cls.items())):
        is_animal = items[0][3]
        groups = [f"cct_loc_{im.get('location', 'unk')}_seq_{im.get('seq_id', im['id'])}" for im, _, _, _ in items]
        if is_animal:
            gmap = _assign_group_splits_within_class(groups, seed=seed + 500 + idx)
        else:
            uniq_g = sorted(set(groups))
            perm_g = list(np.random.default_rng(seed + 800 + idx).permutation(uniq_g))
            cut_test = max(1, round(len(perm_g) * 0.60))
            cut_cal = cut_test + max(1, round(len(perm_g) * 0.20))
            gmap = {}
            for gi, g in enumerate(perm_g):
                gmap[g] = "test_noise" if gi < cut_test else ("calib" if gi < cut_cal else "train")

        for (im, p, h, _), g in zip(items, groups):
            rows.append(
                {
                    "obs_id": f"eval_img_{lbl}_{im['id']}",
                    "modality": "image",
                    "file_path": p.relative_to(project_root).as_posix(),
                    "content_hash": h,
                    "species_label": lbl if is_animal else ("empty" if lbl == "empty" else "vehicle"),
                    "is_animal": is_animal,
                    "is_labelled": True,
                    "is_camera_trap": True,
                    "image_style": "camera_trap",
                    "split": gmap[g],
                    "group_id": g,
                    "site": f"cct_loc_{im.get('location', 'unknown')}",
                    "habitat": "proxy_california_camera_trap",
                    "elevation_m": np.nan,
                    "timestamp": im.get("date_captured"),
                    "device": f"cct_cam_{im.get('location', 'unknown')}",
                    "source_dataset": "CaltechCameraTraps_LILA_BC_proxy",
                    "licence": "CDLA-Permissive-1.0",
                    "source_url": "https://lila.science/datasets/caltech-camera-traps",
                    "attribution": "Caltech Camera Traps (Beery et al. / NPS / USGS via LILA BC)",
                    "is_nilgiris_extension": False,
                    "proxy_data": True,
                }
            )
    return rows


def _fetch_nilgiris_inat_extension(
    project_root: Path,
    eval_dir: Path,
    demo_hashes: set[str],
    max_photos: int = 18,
    max_audio: int = 8,
) -> list[dict[str, Any]]:
    """Fetch CC-licensed Nilgiris wildlife photos & WAVs from iNaturalist API v1 (no key required)."""
    rows: list[dict[str, Any]] = []
    seen_hashes = set(demo_hashes)
    headers = {"User-Agent": USER_AGENT}

    # 1. Photos (explicitly marked is_camera_trap=False, image_style='naturalist_field_photo')
    photo_target_taxa = [
        ("Cuon alpinus", "dhole"),
        ("Panthera pardus", "indian_leopard"),
        ("Moschiola indica", "indian_chevrotain"),
        ("Petaurista philippensis", "indian_giant_flying_squirrel"),
        ("Nyctyornis athertoni", "blue_bearded_bee_eater"),
        ("Hemiprocne coronata", "crested_treeswift"),
    ]
    photo_count = 0
    for sci_name, canon_label in photo_target_taxa:
        if photo_count >= max_photos:
            break
        time.sleep(1.05)  # Respect iNat 60 req/min rate limit
        try:
            resp = requests.get(
                INAT_API,
                params={
                    "lat": 11.41,
                    "lng": 76.70,
                    "radius": 50,
                    "taxon_name": sci_name,
                    "quality_grade": "research",
                    "photos": "true",
                    "photo_license": "cc0,cc-by,cc-by-nc,cc-by-sa",
                    "per_page": 6,
                    "order_by": "votes",
                },
                headers=headers,
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            results = resp.json().get("results", [])
        except requests.RequestException:
            continue

        for obs in results:
            if photo_count >= max_photos:
                break
            photos = obs.get("photos") or []
            if not photos:
                continue
            ph = photos[0]
            lic = str(ph.get("license_code") or "").lower()
            if lic not in ALLOWED_INAT_LICENSES:
                continue
            url = str(ph.get("url") or "").replace("square.", "medium.")
            if not url:
                continue
            ext = ".jpeg" if ".jpeg" in url.lower() else ".jpg"
            dst = eval_dir / "images" / "nilgiris_inat" / f"{canon_label}_{obs['id']}{ext}"
            if not _download_one(url, dst):
                continue
            h = _sha256_file(dst)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            user_login = (obs.get("user") or {}).get("login") or "iNaturalist observer"
            rows.append(
                {
                    "obs_id": f"nilgiris_img_{obs['id']}",
                    "modality": "image",
                    "file_path": dst.relative_to(project_root).as_posix(),
                    "content_hash": h,
                    "species_label": canon_label,
                    "is_animal": True,
                    "is_labelled": True,
                    "is_camera_trap": False,
                    "image_style": "naturalist_field_photo",
                    "split": "nilgiris_extension",
                    "group_id": f"inat_obs_{obs['id']}",
                    "site": str(obs.get("place_guess") or "Nilgiris"),
                    "habitat": "nilgiris_western_ghats",
                    "elevation_m": np.nan,
                    "timestamp": obs.get("observed_on"),
                    "device": "citizen_science_camera",
                    "source_dataset": "iNaturalist_Nilgiris_CC",
                    "licence": lic.upper(),
                    "source_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                    "attribution": f"@{user_login} via iNaturalist ({lic.upper()})",
                    "is_nilgiris_extension": True,
                    "proxy_data": True,
                }
            )
            photo_count += 1

    # 2. Sounds in Nilgiris (place_id=100697, only WAVs for clean torchaudio/soundfile CPU loading)
    time.sleep(1.05)
    try:
        resp = requests.get(
            INAT_API,
            params={
                "place_id": 100697,
                "sounds": "true",
                "quality_grade": "research",
                "per_page": 30,
            },
            headers=headers,
            timeout=20,
        )
        sound_results = resp.json().get("results", []) if resp.status_code == 200 else []
    except requests.RequestException:
        sound_results = []

    audio_count = 0
    for obs in sound_results:
        if audio_count >= max_audio:
            break
        sounds = obs.get("sounds") or []
        if not sounds:
            continue
        snd = sounds[0]
        lic = str(snd.get("license_code") or "").lower()
        file_url = str(snd.get("file_url") or "")
        if lic not in ALLOWED_INAT_LICENSES or ".wav" not in file_url.lower():
            continue
        taxon = obs.get("taxon") or {}
        sci = str(taxon.get("name") or "unknown_bird").lower().replace(" ", "_")
        dst = eval_dir / "audio" / "nilgiris_inat" / f"{sci}_{obs['id']}.wav"
        # Cap downloaded audio clip size cleanly at 8 MB
        try:
            if not (dst.exists() and dst.stat().st_size > 1000):
                time.sleep(0.5)
                ar = requests.get(file_url, headers=headers, timeout=25, stream=True)
                if ar.status_code != 200:
                    continue
                content = bytearray()
                too_big = False
                for chunk in ar.iter_content(chunk_size=65536):
                    content.extend(chunk)
                    if len(content) > 8 * 1024 * 1024:
                        too_big = True
                        break
                if too_big or len(content) < 2000:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(bytes(content))
        except requests.RequestException:
            continue

        h = _sha256_file(dst)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        user_login = (obs.get("user") or {}).get("login") or "iNaturalist recordist"
        rows.append(
            {
                "obs_id": f"nilgiris_aud_{obs['id']}",
                "modality": "audio",
                "file_path": dst.relative_to(project_root).as_posix(),
                "content_hash": h,
                "species_label": sci,
                "is_animal": True,
                "is_labelled": True,
                "is_camera_trap": False,
                "image_style": "audio_clip",
                "split": "nilgiris_extension",
                "group_id": f"inat_obs_{obs['id']}",
                "site": str(obs.get("place_guess") or "Nilgiris"),
                "habitat": "nilgiris_western_ghats",
                "elevation_m": np.nan,
                "timestamp": obs.get("observed_on"),
                "device": "field_recorder",
                "source_dataset": "iNaturalist_Nilgiris_CC",
                "licence": lic.upper(),
                "source_url": f"https://www.inaturalist.org/observations/{obs['id']}",
                "attribution": f"@{user_login} via iNaturalist ({lic.upper()})",
                "is_nilgiris_extension": True,
                "proxy_data": True,
            }
        )
        audio_count += 1

    return rows


def build_eval_pack(
    config_path: str | Path = "configs/default.yaml", project_root: Path | None = None
) -> dict[str, Any]:
    root = project_root or ROOT
    cfg_p = Path(config_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))
    seed = int(cfg.project.seed)

    eval_dir = root / "data" / "eval_pack"
    eval_dir.mkdir(parents=True, exist_ok=True)
    demo_hashes = _demo_pack_hashes(root)

    audio_rows = _build_esc50_rows(root, eval_dir / "media" / "audio", demo_hashes, seed=seed)
    vision_rows = _build_cct_rows(root, eval_dir / "media" / "images", demo_hashes, seed=seed)
    nilgiris_rows = _fetch_nilgiris_inat_extension(root, eval_dir / "media", demo_hashes)

    df = pd.DataFrame(audio_rows + vision_rows + nilgiris_rows)

    # Resolve any cross-class shared Freesound/CCT source recording to a single deterministic split
    core_mask = df["split"] != "nilgiris_extension"
    group_to_split = df.loc[core_mask].groupby("group_id")["split"].agg(lambda s: min(set(s))).to_dict()
    df.loc[core_mask, "split"] = df.loc[core_mask, "group_id"].map(group_to_split)

    # Assert zero hash leakage across splits, zero group straddling, AND zero overlap with demo_pack
    assert len(set(df["content_hash"]) & demo_hashes) == 0, "Hash leakage between demo_pack and eval_pack!"
    hash_split_counts = df.groupby("content_hash")["split"].nunique()
    assert int((hash_split_counts > 1).sum()) == 0, "Hash leakage across eval_pack splits!"
    grp_split_counts = df.loc[core_mask].groupby("group_id")["split"].nunique()
    assert int((grp_split_counts > 1).sum()) == 0, "Group_id leakage across eval_pack splits!"

    df.to_parquet(eval_dir / "eval_manifest.parquet", index=False)
    df.to_csv(eval_dir / "eval_manifest.csv", index=False)

    summary = {
        "total_rows": len(df),
        "demo_pack_hash_overlap": 0,
        "by_modality_split": {
            f"{mod}:{sp}": int(cnt) for (mod, sp), cnt in df.groupby(["modality", "split"]).size().items()
        },
        "by_source_licence": {
            f"{src} [{lic}]": int(cnt) for (src, lic), cnt in df.groupby(["source_dataset", "licence"]).size().items()
        },
        "camera_trap_rows": int(df["is_camera_trap"].sum()),
        "field_photo_rows": int((df["image_style"] == "naturalist_field_photo").sum()),
        "nilgiris_extension_rows": int(df["is_nilgiris_extension"].sum()),
        "skipped_sources": [
            {
                "source": "Xeno-canto API v3",
                "reason": "XENO_CANTO_API_KEY missing in .env; API v2 deprecated; skipped without scraping.",
            }
        ],
    }
    with (eval_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 5A Evaluation Pack (gitignored)")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    summary = build_eval_pack(config_path=args.config, project_root=ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
