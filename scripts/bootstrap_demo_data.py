#!/usr/bin/env python3
"""Build the public working dataset and freeze train/val/test splits."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg

ESC_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
CCT_META_URL = (
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltechcameratraps/labels/caltech_camera_traps.json.zip"
)
CCT_IMAGE_BASE = "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images"

ANIMAL_AUDIO = {
    "dog",
    "rooster",
    "pig",
    "cow",
    "frog",
    "cat",
    "hen",
    "insects",
    "sheep",
    "crow",
    "chirping_birds",
}
NOISE_AUDIO = {
    "rain",
    "sea_waves",
    "crackling_fire",
    "crickets",
    "wind",
    "pouring_water",
    "thunderstorm",
    "helicopter",
    "chainsaw",
    "siren",
    "engine",
    "train",
}
# Held-out species act as fake unknowns. They never enter training.
UNKNOWN_AUDIO = {"sheep", "frog"}
UNKNOWN_IMAGE = {"fox", "bobcat"}
CAMERA_KEEP = {
    "coyote",
    "raccoon",
    "deer",
    "opossum",
    "dog",
    "cat",
    "bird",
    "fox",
    "bobcat",
    "empty",
}
IMAGES_PER_CLASS = 18
AUDIO_PER_CLASS = 16


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already have {dest.name}")
        return dest
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def ensure_esc50() -> Path:
    raw = cfg.RAW / "ESC-50-master"
    if (raw / "meta" / "esc50.csv").exists() and (raw / "audio").exists():
        return raw
    archive = download(ESC_URL, cfg.RAW / "esc50.zip")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(cfg.RAW)
    return raw


def ensure_cct_meta() -> dict:
    archive = download(CCT_META_URL, cfg.RAW / "caltech_camera_traps.json.zip")
    extract_dir = cfg.RAW / "cct_meta"
    extract_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_dir)
    json_files = list(extract_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError("Caltech annotations JSON not found after unzip")
    with json_files[0].open() as fh:
        return json.load(fh)


def fetch_image(rel_name: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    url = f"{CCT_IMAGE_BASE}/{rel_name}"
    try:
        urlretrieve(url, dest)
        return dest.exists() and dest.stat().st_size > 1000
    except Exception as exc:  # noqa: BLE001
        print(f"image download failed {rel_name}: {exc}")
        if dest.exists():
            dest.unlink()
        return False


def assign_site(rng: np.random.Generator) -> dict:
    return cfg.SITES[int(rng.integers(0, len(cfg.SITES)))]


def split_known(ids: list[str], rng: np.random.Generator) -> dict[str, str]:
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    n_train = max(1, int(round(n * 0.60)))
    n_val = max(1, int(round(n * 0.20)))
    mapping = {}
    for i, item in enumerate(ids):
        if i < n_train:
            mapping[item] = "train"
        elif i < n_train + n_val:
            mapping[item] = "val_known"
        else:
            mapping[item] = "test_known"
    return mapping


def build_audio_rows(esc_root: Path, rng: np.random.Generator) -> list[dict]:
    meta = pd.read_csv(esc_root / "meta" / "esc50.csv")
    audio_dir = cfg.RAW / "working" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    known_ids: dict[str, list[str]] = {}
    noise_ids: list[str] = []
    kept_per_class: dict[str, int] = {}

    for rec in meta.itertuples(index=False):
        category = str(rec.category)
        src = esc_root / "audio" / rec.filename
        if not src.exists():
            continue
        if category in ANIMAL_AUDIO:
            kind = "animal"
        elif category in NOISE_AUDIO:
            kind = "noise"
        else:
            continue
        if kept_per_class.get(category, 0) >= AUDIO_PER_CLASS:
            continue
        kept_per_class[category] = kept_per_class.get(category, 0) + 1
        dest = audio_dir / rec.filename
        if not dest.exists():
            shutil.copy2(src, dest)
        obs_id = f"AUD_{rec.filename.replace('.wav', '')}"
        site = assign_site(rng)
        row = {
            "obs_id": obs_id,
            "timestamp": f"2026-06-{int(rng.integers(1, 28)):02d}T{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}:00",
            "site": site["site"],
            "device": f"REC_{int(rng.integers(1, 7)):02d}",
            "lat": site["lat"],
            "lon": site["lon"],
            "elevation_m": site["elevation_m"],
            "habitat": site["habitat"],
            "month": 6,
            "audio_file": str(dest.relative_to(cfg.ROOT)),
            "image_file": "",
            "species": "noise" if kind == "noise" else category,
            "is_noise": kind == "noise",
            "modality": "audio",
            "link_id": "",
            "source": "PROXY: ESC-50",
            "pair_note": "PROXY: audio-only public recording",
        }
        rows.append(row)
        if kind == "noise":
            noise_ids.append(obs_id)
        elif category not in UNKNOWN_AUDIO:
            known_ids.setdefault(category, []).append(obs_id)

    split_map: dict[str, str] = {}
    for ids in known_ids.values():
        split_map.update(split_known(ids, rng))
    noise_ids_sorted = list(noise_ids)
    rng.shuffle(noise_ids_sorted)
    n_noise_train = max(1, int(0.5 * len(noise_ids_sorted)))
    n_noise_val = max(1, int(0.2 * len(noise_ids_sorted)))
    for i, obs_id in enumerate(noise_ids_sorted):
        if i < n_noise_train:
            split_map[obs_id] = "train"
        elif i < n_noise_train + n_noise_val:
            split_map[obs_id] = "val_known"
        else:
            split_map[obs_id] = "test_noise"

    for row in rows:
        if row["species"] in UNKNOWN_AUDIO:
            row["split"] = "test_unknown"
        else:
            row["split"] = split_map[row["obs_id"]]
    return rows


def build_image_rows(meta: dict, rng: np.random.Generator) -> list[dict]:
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    images = {im["id"]: im for im in meta["images"]}
    by_class: dict[str, list] = {name: [] for name in CAMERA_KEEP}
    for ann in meta["annotations"]:
        name = cats.get(ann["category_id"])
        if name not in CAMERA_KEEP:
            continue
        image = images.get(ann["image_id"])
        if image is None:
            continue
        by_class[name].append(image)

    selected = []
    for name, items in by_class.items():
        rng.shuffle(items)
        selected.extend((name, im) for im in items[:IMAGES_PER_CLASS])

    image_dir = cfg.RAW / "working" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, im in selected:
        dest = image_dir / Path(im["file_name"]).name
        jobs.append((name, im, dest))

    ok = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_image, im["file_name"], dest): (name, im, dest) for name, im, dest in jobs}
        for fut in as_completed(futures):
            name, im, dest = futures[fut]
            ok[dest.name] = bool(fut.result())

    rows = []
    known_ids: dict[str, list[str]] = {}
    noise_ids: list[str] = []
    for name, im, dest in jobs:
        if not ok.get(dest.name):
            continue
        obs_id = f"IMG_{Path(im['file_name']).stem}"
        site = assign_site(rng)
        is_noise = name == "empty"
        row = {
            "obs_id": obs_id,
            "timestamp": im.get("datetime") or "2026-06-12T05:10:00",
            "site": site["site"],
            "device": f"CAM_{im.get('location', 0)}",
            "lat": site["lat"],
            "lon": site["lon"],
            "elevation_m": site["elevation_m"],
            "habitat": site["habitat"],
            "month": 6,
            "audio_file": "",
            "image_file": str(dest.relative_to(cfg.ROOT)),
            "species": "noise" if is_noise else name,
            "is_noise": is_noise,
            "modality": "image",
            "link_id": "",
            "source": "PROXY: Caltech Camera Traps",
            "pair_note": "PROXY: camera-trap image; GPS reassigned to Nilgiris demo sites",
        }
        rows.append(row)
        if is_noise:
            noise_ids.append(obs_id)
        elif name not in UNKNOWN_IMAGE:
            known_ids.setdefault(name, []).append(obs_id)

    split_map: dict[str, str] = {}
    for ids in known_ids.values():
        split_map.update(split_known(ids, rng))
    rng.shuffle(noise_ids)
    n_train = max(1, int(0.5 * len(noise_ids))) if noise_ids else 0
    n_val = max(1, int(0.2 * len(noise_ids))) if noise_ids else 0
    for i, obs_id in enumerate(noise_ids):
        if i < n_train:
            split_map[obs_id] = "train"
        elif i < n_train + n_val:
            split_map[obs_id] = "val_known"
        else:
            split_map[obs_id] = "test_noise"

    for row in rows:
        if row["species"] in UNKNOWN_IMAGE:
            row["split"] = "test_unknown"
        else:
            row["split"] = split_map[row["obs_id"]]
    return rows


def build_paired_rows(audio_rows: list[dict], image_rows: list[dict], rng: np.random.Generator) -> list[dict]:
    """Join overlapping labels across datasets ONLY from reserved test_known rows (zero split leakage)."""
    overlap = {"dog", "cat"}
    paired = []
    consumed_audio: set[str] = set()
    consumed_image: set[str] = set()

    for species in sorted(overlap):
        aud = [
            r
            for r in audio_rows
            if r["species"] == species and r["split"] == "test_known" and r["obs_id"] not in consumed_audio
        ]
        img = [
            r
            for r in image_rows
            if r["species"] == species and r["split"] == "test_known" and r["obs_id"] not in consumed_image
        ]
        n = min(2, max(0, len(aud) - 1), max(0, len(img) - 1))
        for i in range(n):
            a, im = aud[i], img[i]
            consumed_audio.add(a["obs_id"])
            consumed_image.add(im["obs_id"])
            site = assign_site(rng)
            pair_id = f"PAIR_{species}_{i:02d}"
            paired.append(
                {
                    "obs_id": pair_id,
                    "timestamp": a["timestamp"],
                    "site": site["site"],
                    "device": "PAIR_DEMO",
                    "lat": site["lat"],
                    "lon": site["lon"],
                    "elevation_m": site["elevation_m"],
                    "habitat": site["habitat"],
                    "month": 6,
                    "audio_file": a["audio_file"],
                    "image_file": im["image_file"],
                    "species": species,
                    "is_noise": False,
                    "modality": "both",
                    "link_id": pair_id,
                    "source": "PROXY: ESC-50 + Caltech Camera Traps",
                    "pair_note": "PROXY: label join across public datasets, not a co-located sensor pair",
                    "split": "test_known",
                }
            )
    # One intentional conflict pair for the demo from unused test_known files only: dog audio + cat image.
    dog_audio = next(
        (
            r
            for r in audio_rows
            if r["species"] == "dog" and r["split"] == "test_known" and r["obs_id"] not in consumed_audio
        ),
        None,
    )
    cat_image = next(
        (
            r
            for r in image_rows
            if r["species"] == "cat" and r["split"] == "test_known" and r["obs_id"] not in consumed_image
        ),
        None,
    )
    if dog_audio and cat_image:
        consumed_audio.add(dog_audio["obs_id"])
        consumed_image.add(cat_image["obs_id"])
        site = assign_site(rng)
        paired.append(
            {
                "obs_id": "PAIR_conflict_dog_cat",
                "timestamp": dog_audio["timestamp"],
                "site": site["site"],
                "device": "PAIR_DEMO",
                "lat": site["lat"],
                "lon": site["lon"],
                "elevation_m": site["elevation_m"],
                "habitat": site["habitat"],
                "month": 6,
                "audio_file": dog_audio["audio_file"],
                "image_file": cat_image["image_file"],
                "species": "conflict",
                "is_noise": False,
                "modality": "both",
                "link_id": "PAIR_conflict_dog_cat",
                "source": "PROXY: ESC-50 + Caltech Camera Traps",
                "pair_note": "PROXY: intentional conflict pair for fusion demo",
                "split": "test_known",
            }
        )

    audio_rows[:] = [r for r in audio_rows if r["obs_id"] not in consumed_audio]
    image_rows[:] = [r for r in image_rows if r["obs_id"] not in consumed_image]
    return paired


def main() -> None:
    rng = np.random.default_rng(cfg.SEED)
    esc_root = ensure_esc50()
    audio_rows = build_audio_rows(esc_root, rng)
    print(f"audio rows: {len(audio_rows)}")
    try:
        meta = ensure_cct_meta()
        image_rows = build_image_rows(meta, rng)
    except Exception as exc:  # noqa: BLE001
        print(f"camera-trap download failed: {exc}")
        image_rows = []
    print(f"image rows: {len(image_rows)}")
    paired_rows = build_paired_rows(audio_rows, image_rows, rng) if image_rows else []
    rows = audio_rows + image_rows + paired_rows
    df = pd.DataFrame(rows)
    cfg.CLEAN.mkdir(parents=True, exist_ok=True)
    out_csv = cfg.CLEAN / "observations.csv"
    df.to_csv(out_csv, index=False)
    proxy_meta_csv = cfg.RAW / "working" / "proxy_observations.csv"
    df.to_csv(proxy_meta_csv, index=False)
    split_path = cfg.CLEAN / "splits.json"
    split_path.write_text(json.dumps(df.groupby("split")["obs_id"].apply(list).to_dict(), indent=2))
    summary = {
        "rows": len(df),
        "splits": df["split"].value_counts().to_dict(),
        "species": df["species"].value_counts().to_dict(),
        "sources": df["source"].value_counts().to_dict(),
        "unknown_species": sorted(UNKNOWN_AUDIO | UNKNOWN_IMAGE),
    }
    (cfg.CLEAN / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
