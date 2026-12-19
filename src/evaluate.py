"""Honest metrics on frozen splits."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate(records: list[dict], observations) -> dict:
    by_id = {r["obs_id"]: r for r in records}
    rows = []
    for rec in observations.itertuples(index=False):
        pred = by_id.get(rec.obs_id)
        if pred is None:
            continue
        rows.append((rec, pred))

    def subset(split):
        return [(a, b) for a, b in rows if a.split == split]

    known = subset("test_known")
    unknown = subset("test_unknown")
    noise = subset("test_noise")

    known_eval = [(a, b) for a, b in known if a.species != "conflict"]
    y_true = [a.species for a, _ in known_eval]
    y_pred = [b["fusion"]["species"] if b["fusion"]["state"] == "KNOWN" else "UNRESOLVED" for _, b in known_eval]
    known_acc = float(accuracy_score(y_true, y_pred)) if y_true else None
    known_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else None
    candidate_pred = [b["fusion"].get("candidate") for _, b in known_eval]
    candidate_acc = float(accuracy_score(y_true, candidate_pred)) if y_true else None
    candidate_f1 = float(f1_score(y_true, candidate_pred, average="macro", zero_division=0)) if y_true else None

    # Open-set: known test vs unknown test, using novelty as the score.
    open_rows = known_eval + unknown
    auroc = None
    if known_eval and unknown:
        y = np.array([0] * len(known_eval) + [1] * len(unknown))
        scores = np.array([b.get("novelty", 0.0) for _, b in open_rows])
        try:
            auroc = float(roc_auc_score(y, scores))
        except ValueError:
            auroc = None

    unknown_recall = None
    if unknown:
        unknown_recall = float(np.mean([b["fusion"]["state"] in {"NOVEL", "AMBIGUOUS"} for _, b in unknown]))

    noise_f1 = None
    if noise or known_eval:
        yt = [1] * len(noise) + [0] * len(known_eval)
        yp = [1 if b["fusion"]["state"] == "NOISE" else 0 for _, b in noise + known_eval]
        if yt:
            noise_f1 = float(f1_score(yt, yp, zero_division=0))

    states = {}
    for _, pred in rows:
        states[pred["fusion"]["state"]] = states.get(pred["fusion"]["state"], 0) + 1

    return {
        "n_records": len(rows),
        "known_accuracy": known_acc,
        "known_macro_f1": known_f1,
        "candidate_accuracy": candidate_acc,
        "candidate_macro_f1": candidate_f1,
        "openset_auroc": auroc,
        "unknown_recall_novel_or_ambiguous": unknown_recall,
        "noise_f1": noise_f1,
        "state_counts": states,
        "n_test_known": len(known_eval),
        "n_test_unknown": len(unknown),
        "n_test_noise": len(noise),
    }
