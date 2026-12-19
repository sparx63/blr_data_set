#!/usr/bin/env python3
"""Run the full pipeline: observations -> predictions.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from src import audit, discovery, evaluate, explain, fusion, habitat, heads, openset, priority  # noqa: E402
from src.audio import embed_recording, unload as unload_audio  # noqa: E402
from src.vision import animal_found_heuristic, embed_image, quality as image_quality  # noqa: E402


def _hour(ts: str) -> int:
    try:
        return int(str(ts)[11:13])
    except Exception:
        return 0


def extract_features(df: pd.DataFrame) -> dict:
    cache_path = cfg.CACHE / "features.npz"
    meta_path = cfg.CACHE / "features_index.json"
    if cache_path.exists() and meta_path.exists():
        payload = np.load(cache_path, allow_pickle=True)
        index = json.loads(meta_path.read_text())
        if index.get("obs_ids") == df["obs_id"].tolist():
            print("loaded cached features")
            return {k: payload[k] for k in payload.files} | {"index": index}

    audio_emb = {}
    image_emb = {}
    audio_meta = {}
    image_meta = {}

    audio_paths = sorted({p for p in df["audio_file"].tolist() if p})
    image_paths = sorted({p for p in df["image_file"].tolist() if p})

    for path in tqdm(audio_paths, desc="audio embeddings"):
        rec = embed_recording(str(cfg.ROOT / path) if not Path(path).is_absolute() else path)
        audio_emb[path] = rec["embedding"]
        audio_meta[path] = {k: rec[k] for k in rec if k not in {"embedding", "window_embeddings"}}

    unload_audio()

    for path in tqdm(image_paths, desc="image embeddings"):
        full = str(cfg.ROOT / path) if not Path(path).is_absolute() else path
        image_emb[path] = embed_image(full)
        image_meta[path] = {
            "quality": image_quality(full),
            "animal_found": animal_found_heuristic(full),
        }

    index = {
        "obs_ids": df["obs_id"].tolist(),
        "audio_paths": audio_paths,
        "image_paths": image_paths,
        "audio_meta": audio_meta,
        "image_meta": image_meta,
    }
    np.savez(
        cache_path,
        **{f"a::{p}": audio_emb[p] for p in audio_paths},
        **{f"i::{p}": image_emb[p] for p in image_paths},
    )
    meta_path.write_text(json.dumps(index))
    packed = {f"a::{p}": audio_emb[p] for p in audio_paths}
    packed.update({f"i::{p}": image_emb[p] for p in image_paths})
    packed["index"] = index
    return packed


def _stack(df: pd.DataFrame, packed: dict, kind: str):
    rows, ids, labels, noise = [], [], [], []
    for rec in df.itertuples(index=False):
        path = rec.audio_file if kind == "audio" else rec.image_file
        if not path:
            continue
        key = ("a::" if kind == "audio" else "i::") + path
        if key not in packed:
            continue
        rows.append(packed[key])
        ids.append(rec.obs_id)
        labels.append(rec.species)
        noise.append(bool(rec.is_noise))
    if not rows:
        return None
    return {
        "X": np.vstack(rows),
        "ids": ids,
        "y": np.array(labels),
        "noise": np.array(noise),
        "df": df[df["obs_id"].isin(ids)].set_index("obs_id").loc[ids].reset_index(),
    }


def _topk(classes, probs, k=3):
    order = np.argsort(probs)[::-1][:k]
    return [[classes[i], float(probs[i])] for i in order]


def main() -> None:
    obs_path = cfg.CLEAN / "observations.csv"
    if not obs_path.exists():
        raise SystemExit("Missing data/clean/observations.csv. Run scripts/bootstrap_demo_data.py first.")

    df = audit.clean(pd.read_csv(obs_path))
    report = audit.audit(df)
    (cfg.OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print("audit", report)

    packed = extract_features(df)
    index = packed["index"]

    audio_all = _stack(df, packed, "audio")
    image_all = _stack(df, packed, "image")

    models = {}
    if audio_all is not None:
        train_mask = (audio_all["df"]["split"] == "train") & (~audio_all["noise"])
        noise_mask = (audio_all["df"]["split"] == "train") & (audio_all["noise"])
        models["audio_head"] = heads.train_head(audio_all["X"][train_mask], audio_all["y"][train_mask])
        if noise_mask.any() and train_mask.any():
            models["audio_noise"] = heads.train_noise(audio_all["X"][train_mask], audio_all["X"][noise_mask])
        models["audio_openset"] = openset.OpenSet(models["audio_head"], audio_all["X"][train_mask])
        val_mask = (audio_all["df"]["split"] == "val_known") & (~audio_all["noise"])
        if val_mask.any():
            models["audio_openset"].fit_norm(audio_all["X"][val_mask])
            models["audio_th"] = openset.pick_threshold(models["audio_openset"].novelty(audio_all["X"][val_mask]))
        else:
            models["audio_openset"].fit_norm(audio_all["X"][train_mask])
            models["audio_th"] = cfg.TH_NOV
        models["audio_bank_X"] = audio_all["X"][train_mask]
        models["audio_bank_ids"] = list(np.array(audio_all["ids"])[train_mask])
        models["audio_bank_y"] = list(audio_all["y"][train_mask])

    if image_all is not None:
        train_mask = (image_all["df"]["split"] == "train") & (~image_all["noise"])
        noise_mask = (image_all["df"]["split"] == "train") & (image_all["noise"])
        models["image_head"] = heads.train_head(image_all["X"][train_mask], image_all["y"][train_mask])
        if noise_mask.any() and train_mask.any():
            models["image_noise"] = heads.train_noise(image_all["X"][train_mask], image_all["X"][noise_mask])
        models["image_openset"] = openset.OpenSet(models["image_head"], image_all["X"][train_mask])
        val_mask = (image_all["df"]["split"] == "val_known") & (~image_all["noise"])
        if val_mask.any():
            models["image_openset"].fit_norm(image_all["X"][val_mask])
            models["image_th"] = openset.pick_threshold(models["image_openset"].novelty(image_all["X"][val_mask]))
        else:
            models["image_openset"].fit_norm(image_all["X"][train_mask])
            models["image_th"] = cfg.TH_NOV
        models["image_bank_X"] = image_all["X"][train_mask]
        models["image_bank_ids"] = list(np.array(image_all["ids"])[train_mask])
        models["image_bank_y"] = list(image_all["y"][train_mask])

    audio_classes = models.get("audio_head", {}).get("classes", [])
    image_classes = models.get("image_head", {}).get("classes", [])
    shared = sorted(set(audio_classes) | set(image_classes))
    prior = habitat.build_prior(df, shared)

    records = []
    novel_emb = []
    novel_ids = []

    for rec in tqdm(df.itertuples(index=False), total=len(df), desc="decide"):
        hab = habitat.lookup(rec.site)
        audio_block = None
        image_block = None
        pa = pi = None
        qa = qi = 0.5
        nov_vals = []
        p_noise_vals = []
        nearest = []

        if rec.audio_file:
            key = "a::" + rec.audio_file
            x = packed[key].reshape(1, -1)
            meta = index["audio_meta"][rec.audio_file]
            probs = heads.predict_proba(models["audio_head"], x)[0]
            p_noise = float(models["audio_noise"].predict_proba(x)[0, 1]) if "audio_noise" in models else float(meta["mean_flat"])
            nov = float(models["audio_openset"].novelty(x)[0])
            audio_block = {
                "file": rec.audio_file,
                "windows": meta["windows"],
                "noise_ratio": meta["noise_ratio"],
                "top_species": _topk(audio_classes, probs),
                "novelty": nov,
                "is_noise": p_noise >= cfg.TH_NOISE,
                "overlap_count": meta["overlap_count"],
                "probs": {c: float(p) for c, p in zip(audio_classes, probs)},
            }
            pa = fusion.align_probs(audio_classes, probs, shared)
            qa = meta["quality"]
            nov_vals.append(nov)
            p_noise_vals.append(p_noise)
            nearest.extend(
                [r["id"] for r in explain.nearest_refs(packed[key], models["audio_bank_X"], models["audio_bank_ids"], models["audio_bank_y"])]
            )
            if rec.split != "train":
                try:
                    audio_block["spectrogram"] = explain.save_spectrogram(rec.obs_id, str(cfg.ROOT / rec.audio_file))
                except Exception as exc:  # noqa: BLE001
                    print(f"spectrogram failed {rec.obs_id}: {exc}")

        if rec.image_file:
            key = "i::" + rec.image_file
            x = packed[key].reshape(1, -1)
            meta = index["image_meta"][rec.image_file]
            probs = heads.predict_proba(models["image_head"], x)[0]
            p_noise = float(models["image_noise"].predict_proba(x)[0, 1]) if "image_noise" in models else (0.8 if not meta["animal_found"] else 0.1)
            nov = float(models["image_openset"].novelty(x)[0])
            image_block = {
                "file": rec.image_file,
                "quality": meta["quality"],
                "animal_found": meta["animal_found"],
                "top_species": _topk(image_classes, probs),
                "novelty": nov,
                "probs": {c: float(p) for c, p in zip(image_classes, probs)},
            }
            pi = fusion.align_probs(image_classes, probs, shared)
            qi = meta["quality"]
            nov_vals.append(nov)
            p_noise_vals.append(p_noise)
            nearest.extend(
                [r["id"] for r in explain.nearest_refs(packed[key], models["image_bank_X"], models["image_bank_ids"], models["image_bank_y"])]
            )

        prior_vec = np.array([prior.get(rec.habitat, prior["_default"]).get(c, 1e-3) for c in shared], dtype=np.float64)
        fused = fusion.fuse(pa, pi, qa, qi, shared, prior=prior_vec)
        novelty = float(np.mean(nov_vals)) if nov_vals else 0.0
        p_noise = float(np.max(p_noise_vals)) if p_noise_vals else 1.0
        quality = float(np.mean([q for q, block in ((qa, audio_block), (qi, image_block)) if block is not None]))
        th_nov = float(np.mean([models.get("audio_th", cfg.TH_NOV), models.get("image_th", cfg.TH_NOV)]))
        conflict = bool(fused and fused["conflict"])
        state = openset.decide(novelty, p_noise, quality, conflict, th_nov)
        species = fused["species"] if fused else None
        plaus = habitat.plausibility(species or "unknown", rec.habitat, prior, hab["lst_c"], hab["ndvi"]) if species else 0.4
        if fused:
            fused_conf = float(fused["conf"])
        else:
            fused_conf = 0.0
        if state != "KNOWN":
            species_out = None if state in {"NOVEL", "NOISE"} else species
        else:
            species_out = species

        record = {
            "obs_id": rec.obs_id,
            "timestamp": rec.timestamp,
            "site": rec.site,
            "device": rec.device,
            "split": rec.split,
            "lat": float(rec.lat),
            "lon": float(rec.lon),
            "true_species": rec.species,
            "pair_note": rec.pair_note,
            "audio": audio_block,
            "image": image_block,
            "habitat": hab,
            "fusion": {
                "state": state,
                "species": species_out,
                "candidate": species,
                "confidence": fused_conf,
                "modalities_used": fused["used"] if fused else [],
                "conflict": conflict,
                "plausibility": plaus,
            },
            "cluster": {"id": -1, "artefact_flag": False},
            "novelty": novelty,
            "quality": quality,
            "eco_anomaly": habitat.eco_anomaly(fused_conf, plaus),
            "priority": 0.0,
            "explanation": "",
            "evidence": {"nearest_refs": nearest[:4]},
            "hour": _hour(rec.timestamp),
        }
        if state in {"NOVEL", "AMBIGUOUS"}:
            vecs = []
            if rec.audio_file:
                vecs.append(packed["a::" + rec.audio_file])
            if rec.image_file:
                vecs.append(packed["i::" + rec.image_file])
            # Cluster in a shared space by padding the available embedding.
            novel_emb.append(vecs[0])
            novel_ids.append(rec.obs_id)
        records.append(record)

    # Cluster novel/ambiguous observations separately per modality length by using the first available embedding.
    umap_rows = []
    if novel_emb:
        # Embeddings may have different dims; cluster audio-sized and image-sized groups independently if needed.
        dims = [e.shape[0] for e in novel_emb]
        labels = np.full(len(novel_emb), -1)
        coords = np.zeros((len(novel_emb), 2))
        for dim in sorted(set(dims)):
            idx = [i for i, d in enumerate(dims) if d == dim]
            sub = np.vstack([novel_emb[i] for i in idx])
            sub_labels, sub_coords = discovery.discover(sub)
            for j, i in enumerate(idx):
                labels[i] = int(sub_labels[j]) if sub_labels[j] < 0 else int(sub_labels[j]) + (0 if dim == min(dims) else 100)
                coords[i] = sub_coords[j]
        cluster_df = pd.DataFrame(
            {
                "obs_id": novel_ids,
                "device": [next(r["device"] for r in records if r["obs_id"] == oid) for oid in novel_ids],
                "site": [next(r["site"] for r in records if r["obs_id"] == oid) for oid in novel_ids],
                "hour": [next(r["hour"] for r in records if r["obs_id"] == oid) for oid in novel_ids],
            }
        )
        flags = discovery.artefact_flags(cluster_df, labels)
        by_id = {r["obs_id"]: r for r in records}
        sizes = pd.Series(labels).value_counts().to_dict()
        for i, oid in enumerate(novel_ids):
            cid = int(labels[i])
            info = flags["clusters"].get(cid, {"artefact_flag": False, "reasons": []})
            by_id[oid]["cluster"] = {
                "id": cid,
                "artefact_flag": bool(info.get("artefact_flag")),
                "reasons": info.get("reasons", []),
            }
            umap_rows.append(
                {
                    "obs_id": oid,
                    "x": float(coords[i, 0]),
                    "y": float(coords[i, 1]),
                    "cluster": cid,
                    "artefact": bool(info.get("artefact_flag")),
                    "state": by_id[oid]["fusion"]["state"],
                }
            )
        cluster_sizes = {int(k): int(v) for k, v in sizes.items()}
    else:
        flags = {"associations": {}, "clusters": {}}
        cluster_sizes = {}

    for rec in records:
        size = cluster_sizes.get(rec["cluster"]["id"], 1)
        rec["priority"] = priority.score(rec, cluster_size=size)
        rec["explanation"] = explain.rationale(rec)
        rec.pop("hour", None)

    (cfg.OUT / "predictions.json").write_text(json.dumps(records, indent=2))
    pd.DataFrame(umap_rows).to_csv(cfg.OUT / "umap_novel.csv", index=False)
    metrics = evaluate.evaluate(records, df)
    metrics["thresholds"] = {
        "audio_novelty": models.get("audio_th"),
        "image_novelty": models.get("image_th"),
        "noise": cfg.TH_NOISE,
    }
    metrics["artefact"] = flags
    metrics["dataset"] = json.loads((cfg.CLEAN / "dataset_summary.json").read_text()) if (cfg.CLEAN / "dataset_summary.json").exists() else {}
    (cfg.OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"wrote {cfg.OUT / 'predictions.json'}")


if __name__ == "__main__":
    main()
