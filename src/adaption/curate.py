"""Catalog curation via Adaption Adaptive Data (with offline deterministic fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.adaption.client import AdaptionClient
from src.config_loader import DEFAULT_ROOT, AppConfig

ECOLOGICAL_BLUEPRINT = (
    "You are an ecological field curation assistant for the Nilgiris Biosphere Reserve. "
    "Ground every statement strictly in the supplied taxonomic, trait, and MODIS/site context. "
    "State explicitly that satellite land-surface temperature (LST) and NDVI describe habitat only "
    "and cannot detect individual animals."
)


def build_catalog_cards(
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
    excluded_species: set[str] | None = None,
) -> pd.DataFrame:
    """Assemble grounded species/habitat/season reference cards from catalog/ tables."""
    cat_dir = cfg.paths.resolve(cfg.paths.catalog_dir, root)
    excl = {s.strip().lower().replace(" ", "_") for s in (excluded_species or set()) if s and s.strip()}
    rows: list[dict[str, Any]] = []

    # 1. State of India's Birds 2026 (Tamil Nadu extent)
    soib_files = (
        sorted((cat_dir / "data" / "birds" / "soib_2026").glob("*Tamil_Nadu*.csv"))
        if (cat_dir / "data" / "birds" / "soib_2026").exists()
        else []
    )
    for p in soib_files[:1]:
        df = pd.read_csv(p).head(40)
        for r in df.itertuples(index=False):
            eng = getattr(r, "_0", None) or getattr(r, "English_Name", None)
            sci = getattr(r, "_1", None) or getattr(r, "Scientific_Name", None)
            hab = getattr(r, "Habitat_Specialization", None)
            mig = getattr(r, "Migratory_Status_within_India", None)
            iucn = getattr(r, "IUCN_Category", None)
            # Access via dict cleanly to handle spaces/dots in column names
            rec_dict = r._asdict()
            eng = eng or rec_dict.get("English Name") or "Unknown bird"
            sci = sci or rec_dict.get("Scientific Name") or ""
            hab = hab or rec_dict.get("Habitat Specialization") or "Unknown habitat"
            mig = mig or rec_dict.get("Migratory Status within India") or "Unknown status"
            iucn = iucn or rec_dict.get("IUCN Category") or "Unassessed"
            rows.append(
                {
                    "prompt": f"Summarize ecological profile and habitat expectations for {eng} ({sci}) in Tamil Nadu / Nilgiris.",
                    "completion": f"{eng} ({sci}) is a {mig} species associated with {hab} habitat (IUCN: {iucn}).",
                    "context": f"source=SoIB_2026_Tamil_Nadu | habitat={hab} | migratory={mig} | iucn={iucn}",
                    "species_key": str(eng).strip().lower().replace(" ", "_"),
                    "source_table": p.name,
                }
            )

    # 2. CamTrapAsia traits
    traits_files = (
        sorted((cat_dir / "data" / "animals" / "camtrapasia").glob("*Traits*.csv"))
        if (cat_dir / "data" / "animals" / "camtrapasia").exists()
        else []
    )
    for p in traits_files[:1]:
        df = pd.read_csv(p).head(30)
        for _, r in df.iterrows():
            binom = str(r.get("binomial_verified") or r.get("species") or "Unknown taxon").strip()
            trophic = str(r.get("trophic_level") or "unknown").strip()
            activity = str(r.get("activity_cycle") or "unknown").strip()
            iucn = str(r.get("IUCN") or "unknown").strip()
            rows.append(
                {
                    "prompt": f"Provide camera-trap trait context for {binom}.",
                    "completion": f"{binom} is recorded with trophic level '{trophic}', activity cycle '{activity}', IUCN '{iucn}'.",
                    "context": f"source=CamTrapAsia_Traits | family={r.get('family')} | trophic={trophic} | activity={activity}",
                    "species_key": binom.lower().replace(" ", "_"),
                    "source_table": p.name,
                }
            )

    # 3. Western Ghats mammals occurrence records
    wgm_path = cat_dir / "data" / "animals" / "western_ghats_mammals" / "occurrence.txt"
    if wgm_path.exists():
        df = pd.read_csv(wgm_path, sep="\t").head(20)
        for _, r in df.iterrows():
            common = str(r.get("verbatimIdentification") or r.get("scientificName") or "Mammal").strip()
            sci = str(r.get("scientificName") or "").strip()
            loc = str(r.get("verbatimLocality") or "Western Ghats").strip()
            rows.append(
                {
                    "prompt": f"Summarize Western Ghats mammal observation context for {common} ({sci}).",
                    "completion": f"{common} ({sci}) has verified field occurrence records in locality '{loc}' (Western Ghats / Nilgiris).",
                    "context": f"source=WesternGhats_Mammals | locality={loc} | lat={r.get('decimalLatitude')} | lon={r.get('decimalLongitude')}",
                    "species_key": common.lower().replace(" ", "_"),
                    "source_table": "western_ghats_mammals/occurrence.txt",
                }
            )

    # 4. MODIS Nilgiris habitat context cards (strict thermal guardrail)
    modis_path = cat_dir / "data" / "plants_forests" / "modis_nilgiris" / "modis_nilgiris_ndvi_evi.csv"
    if modis_path.exists():
        df = pd.read_csv(modis_path)
        grouped = (
            df[df["valid"] == True]
            .groupby(["site", "india_season", "band"], as_index=False)["scaled_value"]
            .mean()
            .head(12)
        )
        for _, r in grouped.iterrows():
            rows.append(
                {
                    "prompt": f"Describe vegetation context for {r['site']} during {r['india_season']} from MODIS {r['band']}.",
                    "completion": (
                        f"In {r['site']} during {r['india_season']}, mean MODIS {r['band']} is {float(r['scaled_value']):.3f}. "
                        "This describes canopy/habitat context only and cannot detect individual animals."
                    ),
                    "context": f"source=MODIS_Nilgiris | site={r['site']} | season={r['india_season']} | band={r['band']}",
                    "species_key": f"habitat_{str(r['site']).lower()}",
                    "source_table": modis_path.name,
                }
            )

    if not rows:
        rows.append(
            {
                "prompt": "Describe Nilgiris shola-grassland ecological context.",
                "completion": "Nilgiris shola-grassland mosaics host endemic birds and amphibians; satellite LST/NDVI describe habitat only.",
                "context": "source=fallback_nilgiris_card",
                "species_key": "habitat_nilgiris",
                "source_table": "fallback",
            }
        )

    if excl:
        filtered = []
        for row in rows:
            sp_key = str(row.get("species_key") or "").lower()
            text_blob = f"{row.get('prompt', '')} {row.get('completion', '')} {sp_key}".lower()
            if sp_key in excl or any(ex in text_blob for ex in excl):
                continue
            filtered.append(row)
        rows = filtered

    max_rows = int(cfg.integrations.adaption.max_curate_rows)
    return pd.DataFrame(rows[:max_rows])


def run_curate(
    client: AdaptionClient,
    cfg: AppConfig,
    root: Path = DEFAULT_ROOT,
    excluded_species: set[str] | None = None,
) -> dict[str, Any]:
    """Curate catalog species/habitat cards through Adaption and save quality metrics."""
    cards_df = build_catalog_cards(cfg, root=root, excluded_species=excluded_species)
    input_csv = cfg.paths.resolve(cfg.paths.adaption_curated_csv, root).with_name("adaption_curated_input.csv")
    output_csv = cfg.paths.resolve(cfg.paths.adaption_curated_csv, root)
    quality_json = cfg.paths.resolve(cfg.paths.adaption_quality_json, root)
    input_csv.parent.mkdir(parents=True, exist_ok=True)
    cards_df.to_csv(input_csv, index=False)

    def _live_curate(sdk: Any) -> dict[str, Any]:
        uploaded = sdk.datasets.upload_file(str(input_csv), name="beyond_canopy_nilgiris_catalog_cards")
        ds_id = uploaded.dataset_id
        sdk.datasets.wait_for_completion(ds_id)
        col_map = {"prompt": "prompt", "completion": "completion", "context": ["context"]}
        recipes = {"recipes": {"deduplication": True, "prompt_rephrase": False}}
        controls = {"length": "concise", "hallucination_mitigation": True, "blueprint": ECOLOGICAL_BLUEPRINT}

        est = sdk.datasets.adapt(
            ds_id,
            column_mapping=col_map,
            recipe_specification=recipes,
            brand_controls=controls,
            job_specification={"max_rows": len(cards_df)},
            estimate=True,
        )
        est_credits = float(getattr(est, "estimated_credits_consumed", 0.0) or 0.0)
        if not client.check_estimate_within_budget(est_credits):
            return {
                "status": "skipped",
                "reason": f"estimate {est_credits} exceeds budget {cfg.integrations.adaption.max_credit_budget}",
                "credits_used": 0.0,
                "result_id_or_link": ds_id,
                "data": None,
            }

        run = sdk.datasets.adapt(
            ds_id,
            column_mapping=col_map,
            recipe_specification=recipes,
            brand_controls=controls,
            job_specification={"max_rows": len(cards_df)},
        )
        sdk.datasets.wait_for_completion(run.dataset_id)
        sdk.datasets.download(run.dataset_id, file_format="csv").write_to_file(str(output_csv))
        ev = sdk.datasets.get_evaluation(run.dataset_id)
        q = getattr(ev, "quality", None)
        return {
            "status": "succeeded",
            "credits_used": est_credits,
            "result_id_or_link": f"https://adaptionlabs.ai/app/datasets/{run.dataset_id}",
            "data": {
                "dataset_id": run.dataset_id,
                "eval_status": getattr(ev, "status", None),
                "score_before": getattr(q, "score_before", None) if q else None,
                "score_after": getattr(q, "score_after", None) if q else None,
                "grade_before": getattr(q, "grade_before", None) if q else None,
                "grade_after": getattr(q, "grade_after", None) if q else None,
                "improvement_percent": getattr(q, "improvement_percent", None) if q else None,
            },
        }

    res = client.run_operation(
        operation="datasets.adapt.curate_catalog",
        dataset_name="beyond_canopy_nilgiris_catalog_cards",
        row_count=len(cards_df),
        fn=_live_curate,
    )

    if res["status"] != "succeeded":
        # Offline deterministic deduplication fallback so curated cards always exist.
        deduped = cards_df.drop_duplicates(subset=["prompt"]).reset_index(drop=True)
        deduped.to_csv(output_csv, index=False)
        quality_payload = {
            "mode": res["status"],
            "reason": res["reason"],
            "input_rows": len(cards_df),
            "curated_rows": len(deduped),
            "duplicates_removed": int(len(cards_df) - len(deduped)),
            "score_before": None,
            "score_after": None,
            "improvement_percent": None,
            "output_csv": str(output_csv),
        }
    else:
        curated_df = pd.read_csv(output_csv) if output_csv.exists() else cards_df
        quality_payload = {
            "mode": "live",
            "reason": None,
            "input_rows": len(cards_df),
            "curated_rows": len(curated_df),
            "duplicates_removed": int(max(0, len(cards_df) - len(curated_df))),
            **(res["data"] or {}),
            "output_csv": str(output_csv),
        }

    quality_json.parent.mkdir(parents=True, exist_ok=True)
    quality_json.write_text(json.dumps(quality_payload, indent=2), encoding="utf-8")
    return quality_payload
