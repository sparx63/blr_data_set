"""Stage 5 CLI runner: per-modality discovery clustering, priority breakdown, deterministic explanations."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio.embed import audio_cache_path
from src.config_loader import AppConfig, ensure_dirs, load_config
from src.discovery.cluster import cluster_modality_space
from src.explain.explain import (
    build_deterministic_evidence,
    build_plain_language_summary,
    export_for_adaption_audit,
)
from src.priority.score import compute_priority_with_breakdown
from src.schemas import ClusterInfo, ClustersResponse, ObservationPrediction
from src.vision.embed import vision_cache_path

_EXCLUDE_KNOWN = {"", "noise", "empty", "unknown", "background", "person", "vehicle", "conflict", "none", "nan"}


def _append_stage5_experiments(
    exp_path: Path,
    cmd: str,
    report: dict[str, Any],
) -> None:
    lines = [
        f"## Stage 5 Discovery, Priority & Explanations ({report['timestamp_utc']})",
        f"- **Command:** `{cmd}`",
        "| Modality | Points Clustered | Clusters | Silhouette | Stability ARI | Labelled n | Purity | ARI (vs held-out) | NMI | Artefact Flagged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mod in ("audio", "image"):
        s = report["spaces"].get(mod, {})
        q = s.get("quality") or {}
        h = s.get("held_out_eval") or {}
        n_lbl = h.get("n_labelled", 0)
        low_note = " (low-n, indicative)" if int(n_lbl) < 30 else ""
        lines.append(
            f"| {mod} | {s.get('n_points', 0)} | {s.get('n_clusters', 0)} | {q.get('silhouette')} | {q.get('stability_ari')} | {n_lbl}{low_note} | {h.get('purity')} | {h.get('ari')} | {h.get('nmi')} | {s.get('artefact_clusters', 0)} |"
        )
    lines.append(
        f"- **Priority & Explanations:** Merged into `outputs/predictions.json` (`{report['n_predictions']}` validated observations; artefact demoted={report['artefact_demoted_count']})."
    )

    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    marker = "## Stage 5 Discovery, Priority & Explanations"
    if marker in existing:
        existing = existing.split(marker, 1)[0]
    exp_path.write_text((existing.rstrip() + "\n\n" + "\n".join(lines) + "\n").lstrip(), encoding="utf-8")


def run_stage5(cfg: AppConfig, project_root: Path | None = None, command_str: str = "") -> dict[str, Any]:
    """Run Stage 5 discovery clustering, priority scoring, and deterministic explanations."""
    root = project_root or ROOT
    ensure_dirs(cfg, root=root)

    preds_path = cfg.paths.resolve(cfg.paths.predictions_json, root=root)
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}. Run `python -m src.openset.run` first.")
    predictions: list[dict[str, Any]] = json.loads(preds_path.read_text(encoding="utf-8"))

    manifest_df = pd.read_parquet(cfg.paths.resolve(cfg.paths.manifest_parquet, root=root))
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    # Map obs_id -> cached embedding & known training banks
    aud_emb_by_obs: dict[str, np.ndarray] = {}
    vis_emb_by_obs: dict[str, np.ndarray] = {}

    for _, r in manifest_df.iterrows():
        oid = str(r["obs_id"])
        ch = str(r.get("content_hash") or "")
        if not ch:
            continue
        mod = str(r["modality"]).lower()
        if mod == "audio":
            p = audio_cache_path(cfg, ch, root=root)
            if p.exists():
                with np.load(p, allow_pickle=False) as d:
                    aud_emb_by_obs[oid] = d["embedding"].astype(np.float32)
        elif mod in {"image", "video"}:
            p = vision_cache_path(cfg, ch, root=root)
            if p.exists():
                with np.load(p, allow_pickle=False) as d:
                    vis_emb_by_obs[oid] = d["embedding"].astype(np.float32)

    # Known training reference banks + class frequencies from train split ONLY
    train_known_rows = manifest_df[
        (manifest_df["split"] == "train")
        & (manifest_df["is_labelled"] == True)
        & (~manifest_df["is_noise"].astype(bool))
    ]
    class_train_counts: dict[str, int] = {}
    known_aud_embs, known_aud_lbls = [], []
    known_vis_embs, known_vis_lbls = [], []
    for _, r in train_known_rows.iterrows():
        lbl = str(r.get("species_label") or "").strip().lower()
        if lbl in _EXCLUDE_KNOWN or lbl in held_out:
            continue
        class_train_counts[lbl] = class_train_counts.get(lbl, 0) + 1
        oid = str(r["obs_id"])
        if str(r["modality"]).lower() == "audio" and oid in aud_emb_by_obs:
            known_aud_embs.append(aud_emb_by_obs[oid])
            known_aud_lbls.append(lbl)
        elif str(r["modality"]).lower() in {"image", "video"} and oid in vis_emb_by_obs:
            known_vis_embs.append(vis_emb_by_obs[oid])
            known_vis_lbls.append(lbl)

    target_states = {"potential_unknown"}
    if bool(cfg.clustering.include_ambiguous):
        target_states.add("ambiguous")

    # Separate discovery observations per modality space (never mix spaces!)
    aud_rows, aud_vecs = [], []
    vis_rows, vis_vecs = [], []
    for rec in predictions:
        if rec.get("state") not in target_states:
            continue
        oid = str(rec["obs_id"])
        if rec.get("audio") and oid in aud_emb_by_obs:
            aud_rows.append(rec)
            aud_vecs.append(aud_emb_by_obs[oid])
        elif rec.get("image"):
            # Look up by exact obs_id or linked visual obs_id
            v_vec = vis_emb_by_obs.get(oid)
            if v_vec is None:
                v_file = str(rec["image"].get("file") or "")
                match = manifest_df[manifest_df["file_path"] == v_file]
                if len(match) > 0:
                    v_vec = vis_emb_by_obs.get(str(match.iloc[0]["obs_id"]))
            if v_vec is not None:
                vis_rows.append(rec)
                vis_vecs.append(v_vec)

    aud_res = cluster_modality_space(
        modality="audio",
        rows=aud_rows,
        embeddings=np.stack(aud_vecs, axis=0) if aud_vecs else np.zeros((0, 0), dtype=np.float32),
        cfg=cfg,
        known_ref_embs=np.stack(known_aud_embs, axis=0) if known_aud_embs else None,
        known_ref_labels=known_aud_lbls,
    )
    vis_res = cluster_modality_space(
        modality="image",
        rows=vis_rows,
        embeddings=np.stack(vis_vecs, axis=0) if vis_vecs else np.zeros((0, 0), dtype=np.float32),
        cfg=cfg,
        known_ref_embs=np.stack(known_vis_embs, axis=0) if known_vis_embs else None,
        known_ref_labels=known_vis_lbls,
    )

    assignments = {**aud_res["assignments"], **vis_res["assignments"]}
    all_cards = list(aud_res["cluster_cards"]) + list(vis_res["cluster_cards"])
    clusters_resp = ClustersResponse(
        associations={
            "audio": aud_res["artefacts"].get("associations", {}),
            "image": vis_res["artefacts"].get("associations", {}),
        },
        clusters=all_cards,
    )

    # Merge clusters, priority breakdown & deterministic explanations back into predictions.json
    updated_preds: list[dict[str, Any]] = []
    artefact_demoted = 0
    for rec in predictions:
        oid = str(rec["obs_id"])
        asg = assignments.get(oid)
        if asg:
            rec["cluster_id"] = asg["cluster_id"]
            rec["cluster"] = {
                "cluster_id": asg["cluster_id"],
                "modality_space": asg["modality_space"],
                "size": asg["size"],
                "coherence": asg["coherence"],
                "artefact_flag": asg["artefact_flag"],
                "reasons": asg["reasons"],
            }
        else:
            rec["cluster_id"] = None
            rec["cluster"] = ClusterInfo().model_dump()

        prio, breakdown = compute_priority_with_breakdown(rec, class_train_counts=class_train_counts, cfg=cfg)
        rec["investigation_priority"] = prio
        rec["priority_breakdown"] = breakdown.model_dump()
        if "artefact_cluster_demoted" in breakdown.penalties:
            artefact_demoted += 1

        ev_list = build_deterministic_evidence(rec)
        rec["evidence"] = [e.model_dump() for e in ev_list]
        rec["explanation"] = build_plain_language_summary(rec, ev_list)

        # Strip transient internal 'coherence' inside ClusterInfo before validating schema
        clean_cluster = ClusterInfo(
            cluster_id=rec["cluster"].get("cluster_id"),
            modality_space=rec["cluster"].get("modality_space"),
            size=int(rec["cluster"].get("size", 0)),
            artefact_flag=bool(rec["cluster"].get("artefact_flag", False)),
            reasons=list(rec["cluster"].get("reasons") or []),
        )
        rec["cluster"] = clean_cluster.model_dump()

        validated = ObservationPrediction.model_validate(rec)
        updated_preds.append(validated.model_dump())

    preds_path.write_text(json.dumps(updated_preds, indent=2), encoding="utf-8")

    # Sync updated priority back into UMAP visualization CSVs (strictly separate files per modality)
    prio_lookup = {r["obs_id"]: r["investigation_priority"] for r in updated_preds}
    out_dir = cfg.paths.resolve(cfg.paths.outputs_dir, root=root)
    for mod, pts in (("audio", aud_res["umap_points"]), ("image", vis_res["umap_points"])):
        for pt in pts:
            pt["priority"] = prio_lookup.get(pt["obs_id"], pt["priority"])
        csv_path = out_dir / f"umap_{mod}.csv"
        df_u = pd.DataFrame(
            pts,
            columns=["obs_id", "modality_space", "x", "y", "cluster_id", "artefact_flag", "state", "priority"],
        )
        df_u.to_csv(csv_path, index=False)

    # Also write umap_novel.csv contract table with rows tagged by modality_space
    all_umap = aud_res["umap_points"] + vis_res["umap_points"]
    pd.DataFrame(
        all_umap,
        columns=["obs_id", "modality_space", "x", "y", "cluster_id", "artefact_flag", "state", "priority"],
    ).to_csv(cfg.paths.resolve(cfg.paths.umap_csv, root=root), index=False)

    clusters_payload = clusters_resp.model_dump()
    clusters_payload["evaluation"] = {
        "audio": {"quality": aud_res["quality"], "held_out_eval": aud_res["held_out_eval"]},
        "image": {"quality": vis_res["quality"], "held_out_eval": vis_res["held_out_eval"]},
    }
    clusters_path = cfg.paths.resolve(cfg.paths.clusters_json, root=root)
    clusters_path.write_text(json.dumps(clusters_payload, indent=2), encoding="utf-8")

    export_for_adaption_audit(updated_preds, cfg, root)

    report = {
        "stage": "stage_5_discovery_priority_explain",
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_predictions": len(updated_preds),
        "artefact_demoted_count": artefact_demoted,
        "spaces": {
            "audio": {
                "n_points": aud_res["n_points"],
                "n_clusters": aud_res["n_clusters"],
                "quality": aud_res["quality"],
                "held_out_eval": aud_res["held_out_eval"],
                "artefact_clusters": sum(1 for c in aud_res["cluster_cards"] if c.artefact_flag),
            },
            "image": {
                "n_points": vis_res["n_points"],
                "n_clusters": vis_res["n_clusters"],
                "quality": vis_res["quality"],
                "held_out_eval": vis_res["held_out_eval"],
                "artefact_clusters": sum(1 for c in vis_res["cluster_cards"] if c.artefact_flag),
            },
        },
        "outputs": {
            "clusters_json": str(clusters_path),
            "umap_audio_csv": str(out_dir / "umap_audio.csv"),
            "umap_image_csv": str(out_dir / "umap_image.csv"),
            "predictions_json": str(preds_path),
        },
    }

    metrics_path = cfg.paths.resolve(cfg.paths.metrics_json, root=root)
    m_json = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    m_json["stage_5"] = report
    metrics_path.write_text(json.dumps(m_json, indent=2), encoding="utf-8")

    _append_stage5_experiments(
        cfg.paths.resolve(cfg.models.experiments_md, root=root),
        command_str or "python -m src.discovery.run --config configs/default.yaml",
        report,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5 discovery clustering, priority & explanations runner.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    rep = run_stage5(cfg, project_root=ROOT, command_str="python -m src.discovery.run --config configs/default.yaml")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
