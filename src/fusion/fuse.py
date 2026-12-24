"""Support-masked late fusion, explicit link-key pairing, conflict detection, and drop-modality eval."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config_loader import AppConfig
from src.ecology.prior import EcologicalPriorModel
from src.openset.decide import DecisionOutcome, two_stage_decision
from src.schemas import AssociationTypeLiteral, EvidenceItem, ModalityLiteral

_AVIAN_TAXA = {
    "bird",
    "crow",
    "rooster",
    "hen",
    "white_cheeked_barbet",
    "coppersmith_barbet",
    "red_whiskered_bulbul",
}


def _taxon_guild(species: str | None) -> str:
    s = str(species or "").strip().lower()
    if s in _AVIAN_TAXA or "barbet" in s or "bulbul" in s:
        return "avian"
    if s in {"deer", "sambar", "muntjac", "chital"}:
        return "cervid_ungulate"
    if s in {"dog", "cat", "fox", "bobcat", "leopard", "tiger"}:
        return "terrestrial_carnivore"
    if s in {"frog", "toad"}:
        return "amphibian"
    if s in {"sheep", "cow", "pig", "horse"}:
        return "domestic_ungulate"
    return s or "unknown_taxon"


def _are_taxonomically_compatible(sp_a: str, sp_b: str) -> bool:
    if sp_a == sp_b:
        return True
    if "bird" in (sp_a, sp_b) and _taxon_guild(sp_a) == "avian" and _taxon_guild(sp_b) == "avian":
        return True
    return {"hen", "rooster"} == {sp_a, sp_b}


def classify_pair_association(
    audio_probs: dict[str, float] | None,
    vision_probs: dict[str, float] | None,
    *,
    cfg: AppConfig,
    link_reason: str = "explicit_link_id",
    dt_s: float | None = None,
    same_subject: bool | None = None,
) -> dict[str, Any]:
    """Classify modality pair into single_modality | supporting_same_event | independent_same_habitat | contradictory_same_subject.

    Removes automatic species-mismatch -> conflict: only contradictory evidence on the same subject
    triggers conflict=True or lowers confidence.
    """
    if not audio_probs or not vision_probs:
        present_taxa = []
        if audio_probs:
            present_taxa.append(max(audio_probs.items(), key=lambda kv: kv[1])[0])
        if vision_probs:
            present_taxa.append(max(vision_probs.items(), key=lambda kv: kv[1])[0])
        return {
            "association_type": "single_modality",
            "conflict": False,
            "conflict_detail": None,
            "association_reason": "Single active biological modality; optional companion modality absent or filtered.",
            "associated_taxa": present_taxa,
        }

    top_a, p_a = max(audio_probs.items(), key=lambda kv: kv[1])
    top_v, p_v = max(vision_probs.items(), key=lambda kv: kv[1])
    c_th = float(cfg.fusion.conflict_conf_threshold)
    taxa = sorted({str(top_a), str(top_v)})

    is_explicit_link = "explicit_link_id" in str(link_reason)
    same_ev_win = float(cfg.fusion.same_event_window_s)
    within_event_dt = dt_s is not None and float(dt_s) <= same_ev_win
    both_confident = float(p_a) >= c_th and float(p_v) >= c_th

    # 1. Supporting evidence for the same event
    if _are_taxonomically_compatible(top_a, top_v):
        return {
            "association_type": "supporting_same_event",
            "conflict": False,
            "conflict_detail": None,
            "association_reason": (
                f"Audio ('{top_a}', {p_a:.2f}) and vision ('{top_v}', {p_v:.2f}) provide supporting evidence for the same biological event ({link_reason})."
            ),
            "associated_taxa": taxa,
        }

    # If explicitly marked NOT same subject -> independent co-occurrence in habitat
    if same_subject is False:
        return {
            "association_type": "independent_same_habitat",
            "conflict": False,
            "conflict_detail": None,
            "association_reason": (
                f"Independent co-occurring species in same habitat: audio='{top_a}' ({p_a:.2f}), image='{top_v}' ({p_v:.2f})."
            ),
            "associated_taxa": taxa,
        }

    # 2. Check whether disagreement genuinely contradicts about the SAME subject
    guild_a = _taxon_guild(top_a)
    guild_b = _taxon_guild(top_v)
    same_guild = guild_a == guild_b
    subject_locked = bool(same_subject is True) or (is_explicit_link and same_guild) or (within_event_dt and same_guild)

    if both_confident and subject_locked:
        detail = (
            f"Contradictory same-subject evidence: acoustic head predicts '{top_a}' ({p_a:.2f}) "
            f"while visual head predicts '{top_v}' ({p_v:.2f}) on {link_reason}."
        )
        return {
            "association_type": "contradictory_same_subject",
            "conflict": True,
            "conflict_detail": detail,
            "association_reason": detail,
            "associated_taxa": taxa,
        }

    # 3. Distinct ecological guilds / unconfirmed single-subject co-occurrence -> independent_same_habitat (non-conflict!)
    return {
        "association_type": "independent_same_habitat",
        "conflict": False,
        "conflict_detail": None,
        "association_reason": (
            f"Cross-taxon non-conflict in same habitat ({guild_a} '{top_a}' {p_a:.2f} + {guild_b} '{top_v}' {p_v:.2f}); treated as independent co-occurring observations."
        ),
        "associated_taxa": taxa,
    }


def link_observations(manifest_df: pd.DataFrame, cfg: AppConfig) -> list[dict[str, Any]]:
    """Group manifest rows ONLY when explicit link_id exists or same-site timestamp <= link window."""
    df = manifest_df.copy()
    has_link_id = df["link_id"].fillna("").astype(str).str.strip() != ""
    linked_df = df[has_link_id]
    unlinked_df = df[~has_link_id]

    groups: list[dict[str, Any]] = []
    # 1. Explicit link_id pairs
    for lid, grp in linked_df.groupby("link_id", sort=False):
        aud_rows = grp[grp["modality"] == "audio"]
        vis_rows = grp[grp["modality"].isin(["image", "video"])]
        a_row = aud_rows.iloc[0].to_dict() if len(aud_rows) > 0 else None
        v_row = vis_rows.iloc[0].to_dict() if len(vis_rows) > 0 else None
        if a_row is None and v_row is None:
            continue
        pair_id = str(a_row["obs_id"]) if a_row is not None else str(v_row["obs_id"])  # type: ignore[index]
        groups.append(
            {
                "group_key": pair_id,
                "link_reason": f"explicit_link_id:{lid}",
                "dt_s": 0.0,
                "same_subject": None,
                "audio_row": a_row,
                "vision_row": v_row,
            }
        )

    # 2. Optional timestamp + site link ONLY within explicit window across distinct modalities
    win_s = float(cfg.input.timestamp_link_window_s)
    req_site = bool(cfg.input.require_same_site_for_link)
    used_indices: set[int] = set()

    if win_s > 0:
        unlinked_aud = unlinked_df[unlinked_df["modality"] == "audio"]
        unlinked_vis = unlinked_df[unlinked_df["modality"].isin(["image", "video"])]
        vis_items = []
        for idx, r in unlinked_vis.iterrows():
            ts = _parse_ts(r.get("timestamp"))
            if ts is not None:
                vis_items.append((idx, str(r.get("site") or ""), ts, r.to_dict()))

        for idx_a, r_a in unlinked_aud.iterrows():
            ts_a = _parse_ts(r_a.get("timestamp"))
            site_a = str(r_a.get("site") or "")
            if ts_a is None:
                continue
            best_match = None
            best_dt = win_s + 1.0
            for idx_v, site_v, ts_v, d_v in vis_items:
                if idx_v in used_indices:
                    continue
                if req_site and (not site_a or site_a != site_v):
                    continue
                dt = abs((ts_a - ts_v).total_seconds())
                if dt <= win_s and dt < best_dt:
                    best_dt = dt
                    best_match = (idx_v, d_v)
            if best_match is not None:
                used_indices.add(int(idx_a))
                used_indices.add(int(best_match[0]))
                groups.append(
                    {
                        "group_key": str(r_a["obs_id"]),
                        "link_reason": f"timestamp_site_window:{best_dt:.1f}s",
                        "dt_s": round(float(best_dt), 2),
                        "same_subject": None,
                        "audio_row": r_a.to_dict(),
                        "vision_row": best_match[1],
                    }
                )

    # 3. Remaining unlinked rows stay single-modality (never silently paired)
    for idx, r in unlinked_df.iterrows():
        if int(idx) in used_indices:
            continue
        mod = str(r["modality"])
        d = r.to_dict()
        groups.append(
            {
                "group_key": str(r["obs_id"]),
                "link_reason": "single_modality_unlinked",
                "dt_s": None,
                "same_subject": None,
                "audio_row": d if mod == "audio" else None,
                "vision_row": d if mod in ("image", "video") else None,
            }
        )

    return groups


def _parse_ts(val: Any) -> datetime | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def support_masked_late_fusion(
    audio_probs: dict[str, float] | None,
    vision_probs: dict[str, float] | None,
    audio_quality: float,
    vision_quality: float,
    cfg: AppConfig,
    *,
    link_reason: str = "explicit_link_id",
    dt_s: float | None = None,
    same_subject: bool | None = None,
) -> tuple[dict[str, float], bool, str | None]:
    """Late fusion with vocabulary support masking and evidence-aware pair association."""
    fcfg = cfg.fusion
    q_floor = float(fcfg.min_quality_floor)
    w_a = float(fcfg.audio_weight) * max(q_floor, float(audio_quality)) if audio_probs else 0.0
    w_v = float(fcfg.image_weight) * max(q_floor, float(vision_quality)) if vision_probs else 0.0

    vocab = sorted(set(audio_probs or {}) | set(vision_probs or {}))
    if not vocab:
        return {}, False, None

    assoc = classify_pair_association(
        audio_probs,
        vision_probs,
        cfg=cfg,
        link_reason=link_reason,
        dt_s=dt_s,
        same_subject=same_subject,
    )

    raw: dict[str, float] = {}
    if assoc["association_type"] == "independent_same_habitat" and audio_probs and vision_probs:
        # Independent co-occurring observations in same habitat do not dilute each other's probabilities
        for cls_name in vocab:
            pa = float(audio_probs.get(cls_name, 0.0))
            pv = float(vision_probs.get(cls_name, 0.0))
            raw[cls_name] = max(pa, pv)
    else:
        for cls_name in vocab:
            num = 0.0
            den = 0.0
            if audio_probs is not None and cls_name in audio_probs:
                num += w_a * float(audio_probs[cls_name])
                den += w_a
            if vision_probs is not None and cls_name in vision_probs:
                num += w_v * float(vision_probs[cls_name])
                den += w_v
            raw[cls_name] = (num / den) if den > 1e-12 else 0.0

    tot = sum(raw.values())
    fused = {c: float(v / tot) for c, v in raw.items()} if tot > 1e-12 else {c: 1.0 / len(vocab) for c in vocab}
    return fused, bool(assoc["conflict"]), assoc["conflict_detail"]


def fuse_observation_group(
    *,
    audio_obs: dict[str, Any] | None,
    vision_obs: dict[str, Any] | None,
    eco_prior: EcologicalPriorModel | None,
    site: str | None,
    habitat: str | None,
    elevation_m: float | None,
    timestamp: str | None,
    cfg: AppConfig,
    link_reason: str = "explicit_link_id",
    dt_s: float | None = None,
    same_subject: bool | None = None,
) -> dict[str, Any]:
    """Fuse modality predictions, apply bounded ecological prior, detect conflicts, run two-stage decision."""
    a_active = audio_obs is not None and bool(audio_obs.get("bio_gate_passed")) and not bool(audio_obs.get("is_noise"))
    v_active = (
        vision_obs is not None
        and bool(vision_obs.get("bio_gate_passed"))
        and not bool(vision_obs.get("is_noise"))
        and not bool(vision_obs.get("untrusted_empty"))
    )

    modalities_used: list[ModalityLiteral] = []
    if a_active:
        modalities_used.append("audio")
    if v_active:
        modalities_used.append("image")

    # Handle case where neither passed biological gate (either noise or untrusted empty / borderline)
    if not a_active and not v_active:
        # Delegate to two_stage_decision on primary available modality.
        primary_mod = "image" if vision_obs is not None and audio_obs is None else "audio"
        src = vision_obs if primary_mod == "image" else audio_obs
        if src is None:
            outcome = DecisionOutcome("ambiguous", None, None, 0.0, "all_modalities_missing")
            ctx, flag, flag_text = (
                eco_prior.score_context(
                    species=None,
                    confidence=0.0,
                    site=site,
                    habitat=habitat,
                    elevation_m=elevation_m,
                    timestamp=timestamp,
                )
                if eco_prior
                else (None, "unassigned_context", "")
            )
            return {
                "outcome": outcome,
                "modalities_used": [],
                "fused_probs": {},
                "prior_probs": {},
                "novelty_fused": 0.0,
                "threshold_applied": float(cfg.openset.fallback_novelty_threshold),
                "association_type": "single_modality",
                "association_reason": "All biological modalities missing or unreadable.",
                "associated_taxa": [],
                "missing_optional_modality_note": "Both audio and visual modalities missing/unreadable.",
                "conflict": False,
                "conflict_detail": None,
                "habitat_context": ctx,
                "plausibility_flag": flag,
                "plausibility_text": flag_text,
                "extra_evidence": [],
            }

        outcome = two_stage_decision(
            modality=primary_mod,
            p_biological=float(src.get("p_biological", 0.0)),
            bio_gate_passed=bool(src.get("bio_gate_passed", False)),
            is_noise_flag=bool(src.get("is_noise", True)),
            quality=float(src.get("quality", 0.0)),
            top_species=src.get("top_species_name"),
            top_prob=float(src.get("top_species_prob", 0.0)),
            novelty_fused=float(src.get("novelty_fused", 0.0)),
            threshold=float(src.get("threshold", cfg.openset.fallback_novelty_threshold)),
            cfg=cfg,
            untrusted_empty=bool(src.get("untrusted_empty", False)),
            borderline_detector=bool(src.get("borderline_detector", False)),
        )
        ctx, flag, flag_text = (
            eco_prior.score_context(
                species=outcome.candidate,
                confidence=outcome.confidence,
                site=site,
                habitat=habitat,
                elevation_m=elevation_m,
                timestamp=timestamp,
            )
            if eco_prior
            else (None, "unassigned_context", "")
        )
        missing_note = (
            f"Optional companion modality absent/inactive ({'image' if primary_mod == 'audio' else 'audio'}); single-modality confidence preserved."
            if (audio_obs is None or vision_obs is None)
            else None
        )
        return {
            "outcome": outcome,
            "modalities_used": modalities_used,
            "fused_probs": src.get("probs_dict", {}),
            "prior_probs": {},
            "novelty_fused": float(src.get("novelty_fused", 0.0)),
            "threshold_applied": float(src.get("threshold", cfg.openset.fallback_novelty_threshold)),
            "association_type": "single_modality",
            "association_reason": missing_note or "Evaluated single modality gate failure.",
            "associated_taxa": [outcome.candidate] if outcome.candidate else [],
            "missing_optional_modality_note": missing_note,
            "conflict": False,
            "conflict_detail": None,
            "habitat_context": ctx,
            "plausibility_flag": flag,
            "plausibility_text": flag_text,
            "extra_evidence": [],
        }

    # Support-masked late fusion + evidence-aware association layer
    a_probs = audio_obs["probs_dict"] if a_active and audio_obs is not None else None
    v_probs = vision_obs["probs_dict"] if v_active and vision_obs is not None else None
    a_q = float(audio_obs.get("quality", 0.5)) if audio_obs is not None else 0.0
    v_q = float(vision_obs.get("quality", 0.5)) if vision_obs is not None else 0.0

    assoc = classify_pair_association(
        a_probs,
        v_probs,
        cfg=cfg,
        link_reason=link_reason,
        dt_s=dt_s,
        same_subject=same_subject,
    )
    assoc_type: AssociationTypeLiteral = assoc["association_type"]
    conflict = bool(assoc["conflict"])
    conflict_detail = assoc["conflict_detail"]

    if assoc_type == "independent_same_habitat" and a_probs and v_probs:
        # Independent co-occurring animals in the same habitat: preserve focal prediction without dilution
        top_a_p = max(a_probs.values())
        top_v_p = max(v_probs.values())
        focal_is_audio = (top_a_p * max(0.25, a_q)) >= (top_v_p * max(0.25, v_q))
        focal_probs = a_probs if focal_is_audio else v_probs
        fused_probs = dict(focal_probs)
    else:
        fused_probs, _, _ = support_masked_late_fusion(
            a_probs,
            v_probs,
            a_q,
            v_q,
            cfg,
            link_reason=link_reason,
            dt_s=dt_s,
            same_subject=same_subject,
        )

    prior_probs: dict[str, float] = {}
    if eco_prior is not None and fused_probs:
        fused_probs, prior_probs = eco_prior.adjust_posteriors(
            fused_probs,
            site=site,
            habitat=habitat,
            elevation_m=elevation_m,
            timestamp=timestamp,
        )

    top_cls, top_prob = max(fused_probs.items(), key=lambda kv: kv[1]) if fused_probs else (None, 0.0)
    missing_note = None
    if len(modalities_used) == 1:
        # Missing optional modality must NEVER penalize confidence when single_modality_conf_scale == 1.0
        scale = (
            1.0
            if bool(cfg.fusion.penalize_only_contradictory_same_subject)
            else float(cfg.fusion.single_modality_conf_scale)
        )
        top_prob = min(1.0, float(top_prob) * scale)
        missing_mod = "image" if modalities_used == ["audio"] else "audio"
        missing_note = f"Optional modality '{missing_mod}' missing or inactive; confidence not penalized."

    # Fuse open-set novelty and threshold over active biological modalities
    if (
        assoc_type == "independent_same_habitat"
        and a_probs
        and v_probs
        and audio_obs is not None
        and vision_obs is not None
    ):
        top_a_p = max(a_probs.values())
        top_v_p = max(v_probs.values())
        focal_src = audio_obs if (top_a_p * max(0.25, a_q)) >= (top_v_p * max(0.25, v_q)) else vision_obs
        novelty_fused = float(focal_src["novelty_fused"])
        threshold_applied = float(focal_src["threshold"])
        q_eff = float(focal_src.get("quality", 0.5))
        p_bio_eff = float(focal_src["p_biological"])
        primary_mod = "audio" if focal_src is audio_obs else "image"
    elif a_active and v_active and audio_obs is not None and vision_obs is not None:
        wa = float(cfg.fusion.audio_weight) * max(float(cfg.fusion.min_quality_floor), a_q)
        wv = float(cfg.fusion.image_weight) * max(float(cfg.fusion.min_quality_floor), v_q)
        novelty_fused = (wa * float(audio_obs["novelty_fused"]) + wv * float(vision_obs["novelty_fused"])) / (wa + wv)
        threshold_applied = (wa * float(audio_obs["threshold"]) + wv * float(vision_obs["threshold"])) / (wa + wv)
        q_eff = (wa * a_q + wv * v_q) / (wa + wv)
        p_bio_eff = max(float(audio_obs["p_biological"]), float(vision_obs["p_biological"]))
        primary_mod = "audio" if wa >= wv else "image"
    elif a_active and audio_obs is not None:
        novelty_fused = float(audio_obs["novelty_fused"])
        threshold_applied = float(audio_obs["threshold"])
        q_eff = a_q
        p_bio_eff = float(audio_obs["p_biological"])
        primary_mod = "audio"
    else:
        assert vision_obs is not None
        novelty_fused = float(vision_obs["novelty_fused"])
        threshold_applied = float(vision_obs["threshold"])
        q_eff = v_q
        p_bio_eff = float(vision_obs["p_biological"])
        primary_mod = "image"

    outcome = two_stage_decision(
        modality=primary_mod,
        p_biological=p_bio_eff,
        bio_gate_passed=True,
        is_noise_flag=False,
        quality=q_eff,
        top_species=top_cls,
        top_prob=top_prob,
        novelty_fused=novelty_fused,
        threshold=threshold_applied,
        cfg=cfg,
        conflict=conflict,
    )

    ctx, flag, flag_text = (
        eco_prior.score_context(
            species=outcome.candidate if outcome.state in {"known", "ambiguous"} else None,
            confidence=outcome.confidence,
            site=site,
            habitat=habitat,
            elevation_m=elevation_m,
            timestamp=timestamp,
        )
        if eco_prior
        else (None, "unassigned_context", "")
    )

    extra_ev: list[EvidenceItem] = []
    if assoc_type in {"supporting_same_event", "independent_same_habitat"}:
        extra_ev.append(
            EvidenceItem(
                kind="association_evidence",
                modality="fusion",
                summary=str(assoc["association_reason"]),
                label=" + ".join(assoc["associated_taxa"]),
                score=round(float(outcome.confidence), 4),
            )
        )
    if missing_note:
        extra_ev.append(
            EvidenceItem(
                kind="association_evidence",
                modality="fusion",
                summary=missing_note,
                label=top_cls,
                score=round(float(outcome.confidence), 4),
            )
        )
    if conflict and conflict_detail:
        extra_ev.append(
            EvidenceItem(
                kind="conflict_alert",
                modality="fusion",
                summary=conflict_detail,
                label=top_cls,
                score=round(float(outcome.confidence), 4),
            )
        )
    if flag == "habitat_or_elevation_anomaly":
        extra_ev.append(
            EvidenceItem(
                kind="habitat_prior",
                modality="habitat",
                summary=flag_text,
                label=outcome.candidate,
                score=ctx.plausibility if ctx else None,
            )
        )

    return {
        "outcome": outcome,
        "modalities_used": modalities_used,
        "fused_probs": fused_probs,
        "prior_probs": prior_probs,
        "novelty_fused": round(float(novelty_fused), 4),
        "threshold_applied": round(float(threshold_applied), 4),
        "association_type": assoc_type,
        "association_reason": assoc["association_reason"],
        "associated_taxa": assoc["associated_taxa"],
        "missing_optional_modality_note": missing_note,
        "conflict": conflict,
        "conflict_detail": conflict_detail,
        "habitat_context": ctx,
        "plausibility_flag": flag,
        "plausibility_text": flag_text,
        "extra_evidence": extra_ev,
    }


def evaluate_drop_modality(
    groups: list[dict[str, Any]],
    audio_obs_map: dict[str, dict[str, Any]],
    vision_obs_map: dict[str, dict[str, Any]],
    eco_prior: EcologicalPriorModel | None,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Evaluate known-species test accuracy across full vs dropped audio vs dropped image."""
    results: dict[str, Any] = {}
    for mode in ("full", "drop_audio", "drop_image"):
        y_true: list[str] = []
        y_pred: list[str] = []
        n_paired_known = 0
        paired_correct = 0

        for grp in groups:
            a_row = grp["audio_row"] if mode != "drop_audio" else None
            v_row = grp["vision_row"] if mode != "drop_image" else None
            ref_row = a_row or v_row or grp["audio_row"] or grp["vision_row"]
            split = str(ref_row.get("split") or "")
            true_sp = str(ref_row.get("species_label") or "").strip().lower()
            is_lbl = bool(ref_row.get("is_labelled", False))
            is_paired = grp["audio_row"] is not None and grp["vision_row"] is not None
            in_known_eval = split == "test_known" or (is_paired and split == "calib")
            if not in_known_eval or not is_lbl or true_sp in {"", "noise", "conflict", "empty"}:
                continue

            a_obs = audio_obs_map.get(str(a_row["obs_id"])) if a_row else None
            v_obs = vision_obs_map.get(str(v_row["obs_id"])) if v_row else None
            fused = fuse_observation_group(
                audio_obs=a_obs,
                vision_obs=v_obs,
                eco_prior=eco_prior,
                site=ref_row.get("site"),
                habitat=ref_row.get("habitat"),
                elevation_m=ref_row.get("elevation"),
                timestamp=ref_row.get("timestamp"),
                cfg=cfg,
                link_reason=str(grp.get("link_reason") or "explicit_link_id"),
                dt_s=grp.get("dt_s"),
                same_subject=grp.get("same_subject"),
            )
            pred_sp = fused["outcome"].species or fused["outcome"].candidate or "__unpredicted__"
            if split == "test_known":
                y_true.append(true_sp)
                y_pred.append(pred_sp)
            if is_paired:
                n_paired_known += 1
                if pred_sp == true_sp:
                    paired_correct += 1

        acc = round(float(accuracy_score(y_true, y_pred)), 4) if y_true else None
        mf1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4) if y_true else None
        results[mode] = {
            "n_test_known": len(y_true),
            "accuracy": acc,
            "macro_f1": mf1,
            "n_paired_known": n_paired_known,
            "paired_accuracy": round(paired_correct / n_paired_known, 4) if n_paired_known else None,
        }
    return results
