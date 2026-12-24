"""Deterministic, group-level, leakage-free train/calib/val/test splitter."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import DEFAULT_ROOT, AppConfig

EVAL_SPLITS = ("train", "calib", "val_known", "test_known", "test_unknown", "test_noise")


def _allocate_counts(n_groups: int, ratios: dict[str, float]) -> dict[str, int]:
    """Deterministically allocate n_groups across split names, keeping >=1 for train."""
    names = list(ratios.keys())
    if n_groups == 0:
        return {k: 0 for k in names}
    if n_groups == 1:
        return {k: (1 if k == names[0] else 0) for k in names}

    raw = [ratios[k] * n_groups for k in names]
    counts = [int(np.floor(x)) for x in raw]
    if counts[0] == 0:
        counts[0] = 1
    diff = n_groups - sum(counts)
    rem_order = np.argsort([r - np.floor(r) for r in raw])[::-1]
    idx = 0
    while diff > 0:
        counts[int(rem_order[idx % len(names)])] += 1
        diff -= 1
        idx += 1
    while diff < 0:
        for i in range(len(names) - 1, 0, -1):
            if counts[i] > 0 and diff < 0:
                counts[i] -= 1
                diff += 1
        if diff < 0 and counts[0] > 1:
            counts[0] -= 1
            diff += 1
    return dict(zip(names, counts))


def _match_near_dup_groups(
    df: pd.DataFrame,
    near_duplicates: list[dict] | None,
) -> tuple[pd.DataFrame, list[tuple[list[int], list[int]]]]:
    """Merge group_id for near-duplicate pairs so connected components never straddle splits."""
    if not near_duplicates or df.empty:
        return df, []

    norm_paths = [str(fp).replace("\\", "/") for fp in df["file_path"].tolist()]

    def _find_indices(ref: str) -> list[int]:
        target = str(ref).replace("\\", "/").lstrip("./")
        if not target:
            return []
        suffix = "/" + target
        return [i for i, p in enumerate(norm_paths) if p == target or p.endswith(suffix)]

    groups = [str(g) for g in df["group_id"].tolist()]
    unique_groups = list(dict.fromkeys(groups))
    parent = {g: g for g in unique_groups}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    matched_pairs: list[tuple[list[int], list[int]]] = []
    for pair in near_duplicates:
        idx_a = _find_indices(pair.get("file_a", ""))
        idx_b = _find_indices(pair.get("file_b", ""))
        if not idx_a or not idx_b:
            continue
        matched_pairs.append((idx_a, idx_b))
        anchor = groups[idx_a[0]]
        for idx in idx_a[1:] + idx_b:
            union(anchor, groups[idx])

    root_members: dict[str, set[str]] = defaultdict(set)
    for g in unique_groups:
        root_members[find(g)].add(g)

    merged_map = {}
    for g in unique_groups:
        r = find(g)
        merged_map[g] = f"ndgrp::{r}" if len(root_members[r]) > 1 else g

    df["group_id"] = [merged_map[g] for g in groups]
    return df, matched_pairs


def assign_splits(
    manifest_df: pd.DataFrame,
    cfg: AppConfig,
    near_duplicates: list[dict] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Assign deterministic group-level splits and assert zero hash/group/near-dup leakage."""
    df = manifest_df.copy()
    df, near_dup_pairs = _match_near_dup_groups(df, near_duplicates)
    rng = np.random.default_rng(cfg.project.seed)
    held_out = {s.strip().lower() for s in cfg.data.splits.held_out_unknown_species}

    # Build group metadata so every row sharing group_id gets identical split.
    group_rows: dict[str, list[int]] = defaultdict(list)
    for idx, row in df.iterrows():
        group_rows[str(row["group_id"])].append(int(idx))

    group_split: dict[str, str] = {}
    known_groups_by_species: dict[str, list[str]] = defaultdict(list)
    noise_groups: list[str] = []

    for gid in sorted(group_rows.keys()):
        idxs = group_rows[gid]
        sub = df.loc[idxs]
        is_corrupt = all("corrupt" in str(x) for x in sub["quality_flags"])
        if is_corrupt:
            group_split[gid] = "excluded_corrupt"
            continue

        labels = [str(x).strip().lower() for x in sub["species_label"] if pd.notna(x) and str(x).strip()]
        has_noise = bool(sub["is_noise"].any())
        has_labelled = bool(sub["is_labelled"].any())

        if any(lbl in held_out for lbl in labels):
            group_split[gid] = "test_unknown"
        elif has_noise and not any(lbl != "noise" for lbl in labels):
            noise_groups.append(gid)
        elif has_labelled and labels:
            # Stratify by deterministic first label in the group.
            known_groups_by_species[min(labels)].append(gid)
        else:
            group_split[gid] = "unlabeled"

    known_ratios = {
        "train": cfg.data.splits.ratios.train,
        "calib": cfg.data.splits.ratios.calib,
        "val_known": cfg.data.splits.ratios.val_known,
        "test_known": cfg.data.splits.ratios.test_known,
    }
    for species in sorted(known_groups_by_species.keys()):
        gids = list(known_groups_by_species[species])
        rng.shuffle(gids)
        alloc = _allocate_counts(len(gids), known_ratios)
        pos = 0
        for split_name, cnt in alloc.items():
            for g in gids[pos : pos + cnt]:
                group_split[g] = split_name
            pos += cnt

    noise_ratios = {
        "train": cfg.data.splits.noise_ratios.train,
        "calib": cfg.data.splits.noise_ratios.calib,
        "val_known": cfg.data.splits.noise_ratios.val_known,
        "test_noise": cfg.data.splits.noise_ratios.test_noise,
    }
    rng.shuffle(noise_groups)
    n_alloc = _allocate_counts(len(noise_groups), noise_ratios)
    pos = 0
    for split_name, cnt in n_alloc.items():
        for g in noise_groups[pos : pos + cnt]:
            group_split[g] = split_name
        pos += cnt

    df["split"] = [group_split[str(g)] for g in df["group_id"]]

    # Hard leakage assertions on eval splits.
    eval_df = df[df["split"].isin(EVAL_SPLITS)]
    hashed = eval_df[eval_df["content_hash"].fillna("") != ""]
    hash_splits = hashed.groupby("content_hash")["split"].nunique()
    leaked_hashes = hash_splits[hash_splits > 1]
    assert len(leaked_hashes) == 0, f"Content hash leakage across splits: {leaked_hashes.to_dict()}"

    grp_splits = eval_df.groupby("group_id")["split"].nunique()
    leaked_groups = grp_splits[grp_splits > 1]
    assert len(leaked_groups) == 0, f"Group leakage across splits: {leaked_groups.to_dict()}"

    for idx_a, idx_b in near_dup_pairs:
        splits_ab = {str(df.loc[i, "split"]) for i in idx_a + idx_b if str(df.loc[i, "split"]) in EVAL_SPLITS}
        assert len(splits_ab) <= 1, f"Near-duplicate pair straddles splits: {splits_ab}"

    splits_dict: dict[str, list[str]] = {s: [] for s in EVAL_SPLITS}
    for s, sub in df.groupby("split"):
        splits_dict[str(s)] = sorted(sub["obs_id"].astype(str).tolist())

    return df, splits_dict


def save_splits(splits_dict: dict[str, list[str]], cfg: AppConfig, root: Path = DEFAULT_ROOT) -> Path:
    dest = cfg.paths.resolve(cfg.paths.splits_json, root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(splits_dict, indent=2), encoding="utf-8")
    return dest
