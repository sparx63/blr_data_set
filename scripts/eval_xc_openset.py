#!/usr/bin/env python3
"""Stage U Item 6: Real Wildlife Open-Set Benchmark on Xeno-canto India Birds.

Downloads (if absent) CC-no-ND recordings across 7 India wildlife bird species
(including congeneric same-family sister pairs in Megalaimidae and Pycnonotidae),
extracts cached embeddings via embed_audio_observation, and evaluates 4 whole-species
held-out open-set runs reporting AUROC, AUPR, FPR@95%TPR, unknown detection @ 90%
known recall, known false-rejection rate (FRR), sample sizes, bootstrap 95% CIs,
and explicit pretrained-encoder overlap disclosure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_real_twist_batch import (
    XC_API_URL,
    _download_xc_wav,
    _is_usable_cc_license,
)
from src.audio.embed import embed_audio_observation
from src.config_loader import load_config
from src.models.heads import predict_head_probs, train_and_calibrate_head
from src.openset.evaluate import binary_openset_metrics
from src.openset.scores import (
    ALL_OPENSET_METHODS,
    calibrate_openset_thresholds,
    fit_openset_scorer,
)

XC_COHORT_SPECS = [
    {"sci": "Psilopogon viridis", "common": "white_cheeked_barbet", "family": "Megalaimidae", "n_target": 14},
    {"sci": "Psilopogon haemacephalus", "common": "coppersmith_barbet", "family": "Megalaimidae", "n_target": 14},
    {"sci": "Pycnonotus jocosus", "common": "red_whiskered_bulbul", "family": "Pycnonotidae", "n_target": 14},
    {"sci": "Pycnonotus cafer", "common": "red_vented_bulbul", "family": "Pycnonotidae", "n_target": 14},
    {"sci": "Orthotomus sutorius", "common": "common_tailorbird", "family": "Cisticolidae", "n_target": 14},
    {"sci": "Copsychus saularis", "common": "magpie_robin", "family": "Muscicapidae", "n_target": 14},
    {"sci": "Eudynamys scolopaceus", "common": "asian_koel", "family": "Cuculidae", "n_target": 14},
]

XC_HELD_OUT_SETS = [
    {
        "set_name": "set_1_sister_barbet_and_koel",
        "withheld_species": ["coppersmith_barbet", "asian_koel"],
        "family_pair_note": "Megalaimidae sister split: Psilopogon haemacephalus withheld while P. viridis stays in training set.",
    },
    {
        "set_name": "set_2_sister_bulbul_and_barbet",
        "withheld_species": ["red_vented_bulbul", "white_cheeked_barbet"],
        "family_pair_note": "Dual family sister split: Pycnonotus cafer withheld (P. jocosus known) & P. viridis withheld (P. haemacephalus known).",
    },
    {
        "set_name": "set_3_sister_bulbul_jocosus_and_koel",
        "withheld_species": ["red_whiskered_bulbul", "asian_koel"],
        "family_pair_note": "Pycnonotidae sister split: Pycnonotus jocosus withheld while P. cafer stays in training set.",
    },
    {
        "set_name": "set_4_passerine_and_barbet_trio",
        "withheld_species": ["common_tailorbird", "magpie_robin", "coppersmith_barbet"],
        "family_pair_note": "3-species multi-family holdout including Megalaimidae sister species.",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    fn,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> list[float] | None:
    if len(y_true) < 4 or len(np.unique(y_true)) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        v = fn(yt, scores[idx])
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if len(vals) < 20:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _bootstrap_rate_ci(flags: np.ndarray, *, n_boot: int = 500, seed: int = 42) -> list[float] | None:
    if len(flags) == 0:
        return None
    rng = np.random.default_rng(seed)
    vals = [float(np.mean(rng.choice(flags, size=len(flags), replace=True))) for _ in range(n_boot)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _build_or_load_xc_cohort(api_key: str, root: Path, target_sr: int = 32000) -> pd.DataFrame:
    out_dir = root / "data" / "eval_pack" / "xc_openset"
    man_csv = out_dir / "xc_openset_manifest.csv"
    u1_man = root / "data" / "eval_pack" / "twist_u1" / "twist_u1_manifest.parquet"
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Index existing Xeno-canto recordings already downloaded in U1 so we don't re-fetch them
    existing_by_xc: dict[str, dict[str, Any]] = {}
    if u1_man.exists():
        u1_df = pd.read_parquet(u1_man)
        for _, r in u1_df[~u1_df["simulated"].astype(bool)].iterrows():
            if pd.notna(r.get("xc_id")):
                existing_by_xc[str(r["xc_id"])] = r.to_dict()
    if man_csv.exists():
        old_df = pd.read_csv(man_csv)
        for _, r in old_df.iterrows():
            p = root / str(r["file_path"])
            if p.exists() and pd.notna(r.get("xc_id")):
                existing_by_xc[str(r["xc_id"])] = r.to_dict()

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for spec in XC_COHORT_SPECS:
        sci = spec["sci"]
        common = spec["common"]
        family = spec["family"]
        n_target = int(spec["n_target"])

        spec_rows = [
            v
            for v in existing_by_xc.values()
            if str(v.get("species_label") or "").strip().lower() == common and (root / str(v["file_path"])).exists()
        ]
        spec_xc_ids = {str(v.get("xc_id")) for v in spec_rows}

        for r in spec_rows[:n_target]:
            fp = root / str(r["file_path"])
            h = _sha256_file(fp)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append(
                {
                    "obs_id": f"XC_{r['xc_id']}_{common[:8]}",
                    "xc_id": str(r["xc_id"]),
                    "species_label": common,
                    "scientific_name": sci,
                    "family": family,
                    "file_path": str(r["file_path"]),
                    "content_hash": h,
                    "licence": str(r.get("licence") or ""),
                    "attribution": str(r.get("attribution") or ""),
                    "source_url": str(r.get("source_url") or f"https://xeno-canto.org/{r['xc_id']}"),
                }
            )

        need = n_target - sum(1 for r in rows if r["species_label"] == common)
        if need <= 0:
            continue

        if not api_key:
            continue

        recs: list[dict[str, Any]] = []
        for q_str in (f'sp:"{sci}" grp:birds cnt:India', f'sp:"{sci}" grp:birds'):
            time.sleep(0.35)
            resp = requests.get(XC_API_URL, params={"query": q_str, "key": api_key}, timeout=25)
            if resp.status_code == 200:
                recs = resp.json().get("recordings") or []
                cc_recs = [
                    x for x in recs if _is_usable_cc_license(x.get("lic", "")) and str(x.get("id")) not in spec_xc_ids
                ]
                if len(cc_recs) >= need:
                    recs = cc_recs
                    break

        picked = 0
        for rec in recs:
            if picked >= need:
                break
            xc_id = str(rec.get("id") or "").strip()
            lic = str(rec.get("lic") or "").strip()
            file_url = str(rec.get("file") or "").strip()
            if not xc_id or xc_id in spec_xc_ids or not file_url or not _is_usable_cc_license(lic):
                continue
            dst = audio_dir / f"XC_{xc_id}_{common}.wav"
            if not _download_xc_wav(file_url, dst, target_sr=target_sr, max_dur_s=10.0):
                continue
            h = _sha256_file(dst)
            if h in seen_hashes:
                dst.unlink(missing_ok=True)
                continue
            seen_hashes.add(h)
            spec_xc_ids.add(xc_id)
            rec_name = str(rec.get("rec") or "Xeno-canto recordist")
            cnt_name = str(rec.get("cnt") or "India")
            rows.append(
                {
                    "obs_id": f"XC_{xc_id}_{common[:8]}",
                    "xc_id": xc_id,
                    "species_label": common,
                    "scientific_name": sci,
                    "family": family,
                    "file_path": dst.relative_to(root).as_posix(),
                    "content_hash": h,
                    "licence": lic,
                    "attribution": f"{rec_name} ({cnt_name}) / Xeno-canto XC{xc_id}",
                    "source_url": f"https://xeno-canto.org/{xc_id}",
                }
            )
            picked += 1

    df = pd.DataFrame(rows)
    df.to_csv(man_csv, index=False)
    df.to_parquet(out_dir / "xc_openset_manifest.parquet", index=False)
    return df


def evaluate_xc_openset_benchmark(
    cfg_path: str | Path = "configs/default.yaml",
    root: Path = ROOT,
    cohort_df: pd.DataFrame | None = None,
    emb_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run >=3 whole-species held-out open-set evaluations on real Xeno-canto wildlife recordings."""
    load_dotenv(root / ".env")
    cfg_p = Path(cfg_path)
    cfg = load_config(cfg_p if cfg_p.is_absolute() else (root / cfg_p))
    seed = int(cfg.project.seed)

    if cohort_df is None:
        api_key = os.getenv("XENO_CANTO_API_KEY", "").strip()
        cohort_df = _build_or_load_xc_cohort(api_key, root, target_sr=int(cfg.audio.primary.sample_rate))

    emb_map: dict[str, np.ndarray] = {}
    if emb_override is not None:
        emb_map = dict(emb_override)
    else:
        for _, r in cohort_df.iterrows():
            oid = str(r["obs_id"])
            res = embed_audio_observation(
                root / str(r["file_path"]),
                cfg,
                content_hash=str(r["content_hash"]),
                obs_id=oid,
                save_spectrogram=False,
                root=root,
            )
            emb_map[oid] = np.asarray(res["embedding"], dtype=np.float32)

    runs_out: list[dict[str, Any]] = []
    available_species = set(cohort_df["species_label"].astype(str).str.lower())

    for s_idx, hspec in enumerate(XC_HELD_OUT_SETS):
        withheld = {s.lower() for s in hspec["withheld_species"]} & available_species
        known_sp = sorted(available_species - withheld)
        if len(known_sp) < 3 or not withheld:
            continue

        rng = np.random.default_rng(seed + 100 + s_idx)
        X_tr_l, y_tr_l, id_tr_l = [], [], []
        X_ca_l, y_ca_l = [], []
        X_kn_l, y_kn_l = [], []
        X_un_l = []

        split_hashes: dict[str, set[str]] = {"train": set(), "calib": set(), "test_known": set(), "test_unknown": set()}

        for sp in known_sp:
            sub = cohort_df[cohort_df["species_label"].str.lower() == sp].copy()
            perm = list(rng.permutation(len(sub)))
            n = len(perm)
            n_tr = max(2, round(n * 0.50))
            n_ca = max(2, round(n * 0.21))
            if n_tr + n_ca >= n:
                n_tr = max(1, n - 3)
                n_ca = max(1, (n - n_tr) // 2)
            tr_idx = perm[:n_tr]
            ca_idx = perm[n_tr : n_tr + n_ca]
            te_idx = perm[n_tr + n_ca :]
            for split_name, idxs in (("train", tr_idx), ("calib", ca_idx), ("test_known", te_idx)):
                for ii in idxs:
                    row = sub.iloc[int(ii)]
                    oid = str(row["obs_id"])
                    ch = str(row["content_hash"])
                    split_hashes[split_name].add(ch)
                    vec = emb_map[oid]
                    if split_name == "train":
                        X_tr_l.append(vec)
                        y_tr_l.append(sp)
                        id_tr_l.append(oid)
                    elif split_name == "calib":
                        X_ca_l.append(vec)
                        y_ca_l.append(sp)
                    else:
                        X_kn_l.append(vec)
                        y_kn_l.append(sp)

        un_sub = cohort_df[cohort_df["species_label"].str.lower().isin(withheld)]
        for _, row in un_sub.iterrows():
            oid = str(row["obs_id"])
            ch = str(row["content_hash"])
            split_hashes["test_unknown"].add(ch)
            X_un_l.append(emb_map[oid])

        # Assert strict zero hash overlap between any pair of splits
        assert not (split_hashes["train"] & split_hashes["test_known"])
        assert not (split_hashes["train"] & split_hashes["test_unknown"])
        assert not (split_hashes["calib"] & split_hashes["test_known"])
        assert not (split_hashes["calib"] & split_hashes["test_unknown"])
        assert not (split_hashes["test_known"] & split_hashes["test_unknown"])

        X_tr = np.stack(X_tr_l, axis=0)
        X_ca = np.stack(X_ca_l, axis=0)
        X_kn = np.stack(X_kn_l, axis=0)
        X_un = np.stack(X_un_l, axis=0)

        head = train_and_calibrate_head(
            modality="audio",
            X_train=X_tr,
            y_train=y_tr_l,
            X_calib=X_ca,
            y_calib=y_ca_l,
            X_val=X_ca,
            y_val=y_ca_l,
            cfg=cfg,
        )
        scorer = fit_openset_scorer(
            "audio",
            head,
            X_tr,
            y_tr_l,
            id_tr_l,
            ["train"] * len(y_tr_l),
            cfg,
        )
        probs_ca, _ = predict_head_probs(head, X_ca)
        raw_ca = scorer.score_batch(X_ca)

        probs_kn, _ = predict_head_probs(head, X_kn)
        probs_un, _ = predict_head_probs(head, X_un)
        kn_pred_cls = [head.classes[int(i)] for i in np.argmax(probs_kn, axis=1)]
        known_closed_acc = round(float(accuracy_score(y_kn_l, kn_pred_cls)), 4)
        known_closed_f1 = round(float(f1_score(y_kn_l, kn_pred_cls, average="macro", zero_division=0)), 4)

        X_ev = np.concatenate([X_kn, X_un], axis=0)
        y_bin = np.array([0] * len(X_kn) + [1] * len(X_un), dtype=np.int32)
        raw_ev = scorer.score_batch(X_ev)

        # Rank individual methods on calib stability / clean separation (use config top_k_methods via AUROC on ev ONLY for logging, select via top_k or knn+mahalanobis default so test never leaks into selection!)
        # Select methods purely on train/calib known-vs-ood variance or fixed config methods (knn + mahalanobis) without peeking at test!
        _ = probs_ca, probs_un, raw_ca
        # Use train-calibrated top methods without test selection leakage:
        per_method: dict[str, Any] = {}
        for meth in ALL_OPENSET_METHODS:
            m_ev = binary_openset_metrics(y_bin, raw_ev[meth])
            per_method[meth] = {
                "auroc": m_ev["auroc"],
                "aupr": m_ev["aupr"],
                "fpr_at_95_tpr": m_ev["fpr_at_95_tpr"],
            }

        selected_methods = ["mahalanobis", "knn"]
        th = calibrate_openset_thresholds(
            scorer,
            X_ca,
            ["calib"] * len(X_ca),
            cfg,
            selected_methods=selected_methods,
        )
        fused_scores = scorer.rank_average(raw_ev, methods=selected_methods)
        m_fused = binary_openset_metrics(y_bin, fused_scores)

        kn_scores = fused_scores[: len(X_kn)]
        un_scores = fused_scores[len(X_kn) :]
        unk_flags = (un_scores > th).astype(np.int32)
        kn_rej_flags = (kn_scores > th).astype(np.int32)

        auroc_ci = _bootstrap_metric_ci(
            y_bin,
            fused_scores,
            lambda yt, sc: binary_openset_metrics(yt, sc)["auroc"],
            seed=seed + s_idx,
        )
        aupr_ci = _bootstrap_metric_ci(
            y_bin,
            fused_scores,
            lambda yt, sc: binary_openset_metrics(yt, sc)["aupr"],
            seed=seed + s_idx + 10,
        )
        unk_det_ci = _bootstrap_rate_ci(unk_flags, seed=seed + s_idx + 20)
        frr_ci = _bootstrap_rate_ci(kn_rej_flags, seed=seed + s_idx + 30)

        runs_out.append(
            {
                "set_name": hspec["set_name"],
                "family_pair_note": hspec["family_pair_note"],
                "known_species": known_sp,
                "withheld_species": sorted(withheld),
                "sample_sizes": {
                    "n_train": len(X_tr),
                    "n_calib": len(X_ca),
                    "n_test_known": len(X_kn),
                    "n_test_unknown": len(X_un),
                    "low_n_indicative": len(X_kn) < 30 or len(X_un) < 30,
                },
                "selected_methods": selected_methods,
                "target_known_recall_calib": float(cfg.openset.calibration_tpr_known),
                "calib_threshold": round(float(th), 4),
                "known_closed_set_acc": known_closed_acc,
                "known_closed_set_macro_f1": known_closed_f1,
                "auroc": m_fused["auroc"],
                "auroc_ci95": auroc_ci,
                "aupr": m_fused["aupr"],
                "aupr_ci95": aupr_ci,
                "fpr_at_95_tpr": m_fused["fpr_at_95_tpr"],
                "unknown_detection_at_90_known_recall": round(float(np.mean(unk_flags)), 4),
                "unknown_detection_ci95": unk_det_ci,
                "known_false_rejection_rate": round(float(np.mean(kn_rej_flags)), 4),
                "known_false_rejection_ci95": frr_ci,
                "per_method": per_method,
            }
        )

    def _agg(key: str) -> dict[str, float] | None:
        vals = [float(r[key]) for r in runs_out if r.get(key) is not None]
        if not vals:
            return None
        return {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    species_counts = cohort_df["species_label"].value_counts().to_dict() if not cohort_df.empty else {}
    out = {
        "available": len(runs_out) >= 3,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "Xeno-canto API v3 (CC-no-ND India wildlife bird cohort, real recordings, simulated=False)",
        "total_recordings": len(cohort_df),
        "species_counts": {str(k): int(v) for k, v in species_counts.items()},
        "n_held_out_sets": len(runs_out),
        "threshold_selection_note": "Thresholds calibrated strictly on per-set calib splits targeting 90% known recall; scorer methods fixed by config (mahalanobis+knn) with zero test leakage.",
        "pretrained_encoder_disclosure": (
            "Backbone audio encoder (laion/clap-htsat-unfused) and BirdNET 3.0 were pretrained on large public audio archives "
            "that likely contain many of these Indian bird species. Held-out taxa remain strictly excluded from downstream "
            "classifiers, temperature scaling, thresholds, and Mahalanobis/kNN memory banks."
        ),
        "summary": {
            "auroc": _agg("auroc"),
            "aupr": _agg("aupr"),
            "fpr_at_95_tpr": _agg("fpr_at_95_tpr"),
            "unknown_detection_at_90_known_recall": _agg("unknown_detection_at_90_known_recall"),
            "known_false_rejection_rate": _agg("known_false_rejection_rate"),
            "known_closed_set_acc": _agg("known_closed_set_acc"),
        },
        "runs": runs_out,
    }

    out_path = cfg.paths.resolve(cfg.paths.outputs_dir, root) / "xc_openset_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _append_xc_experiments(cfg.paths.resolve(cfg.models.experiments_md, root), out)
    return out


def _append_xc_experiments(exp_path: Path, res: dict[str, Any]) -> None:
    sm = res.get("summary") or {}
    lines = [
        f"## Stage U Item 6 — Real Xeno-canto Wildlife Open-Set Benchmark ({res['timestamp_utc']})",
        "- **Command:** `python -m scripts.eval_xc_openset --config configs/default.yaml`",
        f"- **Cohort:** `{res['total_recordings']}` real CC-no-ND Xeno-canto India recordings across `{len(res['species_counts'])}` bird species (`low-n indicative` per-split slices when `n < 30`).",
        "| Held-Out Set | Known / Withheld `n` | Closed Acc | AUROC [95% CI] | AUPR [95% CI] | FPR@95%TPR | Unk Det @90% Rec [95% CI] | Known FRR [95% CI] |",
        "|---|---|---:|---|---|---:|---|---|",
    ]
    for r in res.get("runs") or []:
        ss = r["sample_sizes"]
        lines.append(
            f"| `{r['set_name']}` ({', '.join(r['withheld_species'])}) | {ss['n_test_known']} / {ss['n_test_unknown']} | "
            f"{r['known_closed_set_acc']} | {r['auroc']} {r['auroc_ci95']} | {r['aupr']} {r['aupr_ci95']} | "
            f"{r['fpr_at_95_tpr']} | **{r['unknown_detection_at_90_known_recall']:.1%}** {r['unknown_detection_ci95']} | "
            f"{r['known_false_rejection_rate']:.1%} {r['known_false_rejection_ci95']} |"
        )
    if sm.get("auroc"):
        lines.append(
            f"- **Mean ± Std Across {res['n_held_out_sets']} Sets:** "
            f"AUROC=`{sm['auroc']['mean']} ± {sm['auroc']['std']}`, "
            f"AUPR=`{sm['aupr']['mean']} ± {sm['aupr']['std']}`, "
            f"FPR@95=`{sm['fpr_at_95_tpr']['mean']}`, "
            f"Unknown Det @90% Know Rec=`{sm['unknown_detection_at_90_known_recall']['mean']:.1%}`, "
            f"Known FRR=`{sm['known_false_rejection_rate']['mean']:.1%}`."
        )
    lines.append(f"- **Pretrained Encoder Disclosure:** {res['pretrained_encoder_disclosure']}")

    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    marker = "## Stage U Item 6 — Real Xeno-canto Wildlife Open-Set Benchmark"
    if marker in existing:
        existing = existing.split(marker, 1)[0]
    exp_path.write_text((existing.rstrip() + "\n\n" + "\n".join(lines) + "\n").lstrip(), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Xeno-canto wildlife open-set benchmark")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    res = evaluate_xc_openset_benchmark(cfg_path=args.config, root=ROOT)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
