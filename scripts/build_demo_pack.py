#!/usr/bin/env python3
"""Build committed small DEMO PACK in data/demo_pack/ and mirror to ../biodiversity_data/."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.vision.quality import analyze_image_quality

ESC50_URL = "https://github.com/karoldvl/ESC-50"
LILA_CCT_URL = "https://lila.science/datasets/caltech-camera-traps"


def _normalize(label: str, aliases: dict[str, str]) -> str:
    k = str(label).strip().lower().replace(" ", "_")
    return str(aliases.get(k, k)).strip().lower()


def _copy_or_fit_image(src: Path, dest: Path, max_side: int = 800) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side))
        rgb.save(dest, format="JPEG", quality=85)


def build_demo_pack(project_root: Path | None = None) -> dict:
    root = project_root or ROOT
    cfg = load_config(root / "configs" / "default.yaml")
    aliases_data = yaml.safe_load((root / "configs" / "taxonomy_aliases.yaml").read_text(encoding="utf-8"))
    synonyms: dict[str, str] = {str(k).lower(): str(v).lower() for k, v in (aliases_data.get("synonyms") or {}).items()}

    demo_dir = root / "data" / "demo_pack"
    ext_dir = root.parent / "biodiversity_data"
    for d in (demo_dir, ext_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    esc_meta = pd.read_csv(root / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv")
    esc_audio = root / "data" / "raw" / "ESC-50-master" / "audio"
    obs_csv = pd.read_csv(root / "data" / "clean" / "observations.csv")

    # Reserve test_unknown species strictly out of known_species.yaml (including aliases).
    unknown_species_spec = [("audio", "frog", 5), ("audio", "sheep", 5), ("image", "bobcat", 5)]
    unknown_canon = {sp for _, sp, _ in unknown_species_spec}
    unknown_aliases = {k for k, v in synonyms.items() if v in unknown_canon} | unknown_canon

    # 1. audio/known/ : 9 clean ESC-50 animal clips
    known_audio_targets = [
        ("chirping_birds", 2),
        ("dog", 2),
        ("cat", 2),
        ("cow", 2),
        ("crow", 1),
    ]
    for raw_cat, count in known_audio_targets:
        canon = _normalize(raw_cat, synonyms)
        assert canon not in unknown_aliases
        sub = esc_meta[esc_meta["category"] == raw_cat].sort_values("filename").head(count)
        for _, r in sub.iterrows():
            fn = str(r["filename"])
            dest = demo_dir / "audio" / "known" / fn
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(esc_audio / fn, dest)
            manifest_rows.append(
                {
                    "file": f"audio/known/{fn}",
                    "modality": "audio",
                    "species": canon,
                    "split": "known_demo",
                    "source": "ESC-50",
                    "licence": "CC BY-NC 3.0 (Freesound CC0/CC-BY clips)",
                    "url": ESC50_URL,
                    "quality_note": f"clean_5s_esc50_raw={raw_cat}",
                }
            )

    # 2. audio/noise/ : 5 ESC-50 environmental/anthropogenic noise clips
    for ncat in ("rain", "wind", "chainsaw", "engine", "thunderstorm"):
        row = esc_meta[esc_meta["category"] == ncat].sort_values("filename").iloc[0]
        fn = str(row["filename"])
        dest = demo_dir / "audio" / "noise" / fn
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(esc_audio / fn, dest)
        manifest_rows.append(
            {
                "file": f"audio/noise/{fn}",
                "modality": "audio",
                "species": "noise",
                "split": "noise_demo",
                "source": "ESC-50",
                "licence": "CC BY-NC 3.0",
                "url": ESC50_URL,
                "quality_note": f"noise_category={ncat}",
            }
        )

    # 3. images/known/ : 10 LILA BC camera-trap images (clear, blurry, night/IR, and 2 empty)
    img_rows = obs_csv[(obs_csv["image_file"].fillna("") != "")].copy()
    scored_animals = []
    empty_imgs = []
    for _, r in img_rows.iterrows():
        sp = _normalize(str(r["species"]), synonyms)
        fp = root / str(r["image_file"])
        if not fp.exists():
            continue
        with Image.open(fp) as im:
            q = analyze_image_quality(im, cfg, file_path=fp)
        item = {"path": fp, "species": sp, "blur": q.blur_var, "bright": q.brightness, "q": q.quality_score}
        if sp in {"empty", "noise"}:
            empty_imgs.append(item)
        elif sp not in unknown_aliases and sp != "conflict":
            scored_animals.append(item)

    used_paths: set[Path] = set()
    chosen_known_imgs: list[tuple[dict, str]] = []

    # 2 night/IR frames (lowest brightness among known animals)
    for item in sorted(scored_animals, key=lambda x: x["bright"]):
        if item["path"] not in used_paths:
            used_paths.add(item["path"])
            chosen_known_imgs.append((item, "night_ir_dark_camera_trap"))
        if len(chosen_known_imgs) == 2:
            break

    # 2 blurry frames (lowest blur variance not yet used)
    for item in sorted(scored_animals, key=lambda x: x["blur"]):
        if item["path"] not in used_paths:
            used_paths.add(item["path"])
            chosen_known_imgs.append((item, f"blurry_low_laplacian_var={item['blur']:.1f}"))
        if len(chosen_known_imgs) == 4:
            break

    # 4 clear daytime-like animal frames across diverse known species
    for item in sorted(scored_animals, key=lambda x: -(x["q"])):
        if item["path"] not in used_paths and item["bright"] >= 0.25:
            used_paths.add(item["path"])
            chosen_known_imgs.append((item, f"clear_camera_trap_q={item['q']:.2f}"))
        if len(chosen_known_imgs) == 8:
            break

    # 2 empty frames (1 dark/low-q, 1 clearer)
    empty_sorted = sorted(empty_imgs, key=lambda x: x["bright"])
    for item, note in ((empty_sorted[0], "empty_frame_dark_night_ir"), (empty_sorted[-1], "empty_frame_clean")):
        if item["path"] not in used_paths:
            used_paths.add(item["path"])
            chosen_known_imgs.append((item, note))

    for idx, (item, note) in enumerate(chosen_known_imgs):
        fn = f"{idx:02d}_{item['species']}_{item['path'].name}"
        dest = demo_dir / "images" / "known" / fn
        _copy_or_fit_image(item["path"], dest)
        manifest_rows.append(
            {
                "file": f"images/known/{fn}",
                "modality": "image",
                "species": "empty" if item["species"] in {"empty", "noise"} else item["species"],
                "split": "noise_demo" if item["species"] in {"empty", "noise"} else "known_demo",
                "source": "Caltech Camera Traps (LILA BC)",
                "licence": "CDLA-Permissive-1.0",
                "url": LILA_CCT_URL,
                "quality_note": note,
            }
        )

    # 4. unknown_test/ : 3 real species x 5 samples each, strictly NOT in known_species.yaml
    for mod, sp, n_cnt in unknown_species_spec:
        if mod == "audio":
            sub = esc_meta[esc_meta["category"] == sp].sort_values("filename").head(n_cnt)
            for _, r in sub.iterrows():
                fn = str(r["filename"])
                dest = demo_dir / "unknown_test" / sp / fn
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(esc_audio / fn, dest)
                manifest_rows.append(
                    {
                        "file": f"unknown_test/{sp}/{fn}",
                        "modality": "audio",
                        "species": sp,
                        "split": "unknown_test",
                        "source": "ESC-50",
                        "licence": "CC BY-NC 3.0",
                        "url": ESC50_URL,
                        "quality_note": f"held_out_unknown_audio_{sp}",
                    }
                )
        else:
            bob_rows = img_rows[img_rows["species"] == sp].head(n_cnt)
            for idx, (_, r) in enumerate(bob_rows.iterrows()):
                src_p = root / str(r["image_file"])
                fn = f"{idx:02d}_{src_p.name}"
                dest = demo_dir / "unknown_test" / sp / fn
                _copy_or_fit_image(src_p, dest)
                manifest_rows.append(
                    {
                        "file": f"unknown_test/{sp}/{fn}",
                        "modality": "image",
                        "species": sp,
                        "split": "unknown_test",
                        "source": "Caltech Camera Traps (LILA BC)",
                        "licence": "CDLA-Permissive-1.0",
                        "url": LILA_CCT_URL,
                        "quality_note": f"held_out_unknown_camera_trap_{sp}",
                    }
                )

    # 5. known_species.yaml : strictly known biological species + safe aliases, zero overlap with unknown_test
    known_canon = sorted(
        {r["species"] for r in manifest_rows if r["split"] == "known_demo" and r["species"] not in {"noise", "empty"}}
    )
    allowed_aliases = {
        k: v for k, v in synonyms.items() if v in known_canon and k not in unknown_aliases and v not in unknown_aliases
    }
    assert set(known_canon).isdisjoint(unknown_aliases), "Known/unknown canonical leak!"
    assert set(allowed_aliases.keys()).isdisjoint(unknown_aliases), "Alias leak into known_species.yaml!"

    known_yaml = {
        "proxy_data": True,
        "known_species": known_canon,
        "excluded_unknown_species": sorted(unknown_canon),
        "excluded_unknown_aliases": sorted(unknown_aliases),
        "allowed_aliases": allowed_aliases,
    }
    (demo_dir / "known_species.yaml").write_text(yaml.safe_dump(known_yaml, sort_keys=False), encoding="utf-8")

    # 6. MANIFEST.csv
    with open(demo_dir / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "modality", "species", "split", "source", "licence", "url", "quality_note"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # 7. README.md
    readme = """# Beyond the Canopy — Committed Proxy Demo Pack (`[PROXY DATA]`)

Small, self-contained evaluation & demo dataset committed under `data/demo_pack/` and mirrored to `../biodiversity_data/`.

## Contents
- `audio/known/`: 9 clean animal recordings from ESC-50 (`bird`, `dog`, `cat`, `cow`, `crow`).
- `audio/noise/`: 5 environmental/anthropogenic noise recordings from ESC-50 (`rain`, `wind`, `chainsaw`, `engine`, `thunderstorm`).
- `images/known/`: 10 LILA BC Caltech Camera Traps frames covering clear wildlife, blurry frames, dark night/IR frames, and 2 `empty` frames.
- `unknown_test/`: 3 held-out species × 5 samples each (`frog` audio, `sheep` audio, `bobcat` images) strictly excluded—along with all aliases from `configs/taxonomy_aliases.yaml`—from `known_species.yaml`.
- `known_species.yaml`: Known species whitelist with explicit unknown & alias exclusion checks.
- `MANIFEST.csv`: Complete provenance, split, source, licence, URL, and quality notes.

## Honest Disclosure
- **Proxy Data:** Audio (ESC-50, CC BY-NC 3.0) and camera-trap imagery (Caltech Camera Traps / LILA BC, CDLA-Permissive-1.0) are public benchmark datasets, **not** co-located field recordings from Nilgiris sensors.
- **No Sensor Co-Location:** Audio and image files originate from separate public archives; paired multimodal evaluation rows are synthetic proxy joins only.

## Regenerate
```bash
python -m scripts.build_demo_pack
```
"""
    (demo_dir / "README.md").write_text(readme, encoding="utf-8")

    # Mirror cleanly to ../biodiversity_data/
    shutil.copytree(demo_dir, ext_dir, dirs_exist_ok=True)

    total_bytes = sum(p.stat().st_size for p in demo_dir.rglob("*") if p.is_file())
    summary = {
        "demo_pack_dir": str(demo_dir),
        "mirror_dir": str(ext_dir),
        "n_files": len(manifest_rows),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "known_species": known_canon,
        "unknown_test_species": sorted(unknown_canon),
    }
    return summary


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description="Build committed Stage 5A DEMO PACK.")
    args = parser.parse_args()
    print(json.dumps(build_demo_pack(), indent=2))
