# Adaption live-account evidence (24 Dec 2026)

Verified from the logged-in Adaption Firefox session for account **Mithul**. No new Adaption job was started. Draft rows were left as drafts. No payment or checkout was opened. Rechecked later on 24 Dec 2026 after earlier Running jobs changed status.

## Plan and credits

- Plan shown: **Free** (`$0`, current plan).
- Starting balance from the earlier plans screenshot: **1,000 credits** (`00-plans-balance-before-1000.png`).
- Live ending balance on this recheck: **0 credits** (`02-plans-balance-0.png`).
- Free plan screenshot: `01-plans-free.png`.

## Dashboard list

Dashboard page 1 of 2 and page 2 of 2 were captured live on the recheck (`03-dashboard-page1-top.png`, `04-dashboard-page1-bottom.png`, `05-dashboard-page2.png`).

| Name | Versions | Status | Gain |
|---|---|---|---|
| `eco_profile_queries` | 2 versions | Success | 105.0% |
| `karnataka_nilgiris_bird_profiles` | not shown | Recipe Selection (draft, not launched) | not shown |
| `nilgiris_weather_summaries` | 2 versions | Success | 71% |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | not shown | Data Configuration (draft) | not shown |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | not shown | Data Configuration (draft) | not shown |
| `modis_habitat_summaries` | 2 versions | Running | — |
| `beyond_canopy_capture_summaries` | 2 versions | Running | — |
| `Beyond the Canopy camera trap traits` | 2 versions | Running | — |
| `Beyond the Canopy Kerala Bird Atlas` | 2 versions | Running | — |
| `Beyond the Canopy Kerala bird profiles` | 2 versions | Running | — |
| `Beyond the Canopy TN Nilgiris bird profiles` | 2 versions | Success | 87.5% |

No failed status was shown. Five launched runs were still **Running** on this recheck. Earlier the same day, `eco_profile_queries` and `nilgiris_weather_summaries` were still Running; both now show Success.

## Success view: TN Nilgiris bird profiles

`Beyond the Canopy TN Nilgiris bird profiles` was opened from the dashboard View link.

- Adapted, 12/24/26, 435 rows.
- Dataset ID shown in the live UI: `59acc5ae-9e67-4fa5-9486-e8d774da7fb6`.
- Quality: **+87.5% relative improvement**, original text **4.0**, adaptive text **7.5**.
- Grade **D** to **B**. Percentile **7.7** to **24.6**.
- Screenshots: `06-tn-success-measure.png`, `07-tn-quality-grade.png`, `08-tn-measure-reconfirm.png`.
- Dashboard recheck still showed Success and Gain 87.5%.

## Success view: eco_profile_queries

`eco_profile_queries` was opened from the dashboard View link after the dashboard showed Success.

- Adapted, 12/24/26, 368 rows.
- Dataset ID shown in the live UI: `0f7343cf-8ae3-43ea-b22b-c6b253e03869`.
- Quality: **+105.0% relative improvement**, original text **4.0**, adaptive text **8.2**.
- Grade **D** to **B**. Percentile **7.6** to **31.5**.
- Screenshots: `11-eco-success-measure.png`, `12-eco-quality-grade.png`.

## Success view: weather summaries

`nilgiris_weather_summaries` was opened from the dashboard View link after the dashboard showed Success. An earlier capture the same day showed Gain 71% while the dashboard status was still Running. This recheck records the Success status now shown.

- Adapted, 12/24/26, 2,196 rows.
- Dataset ID shown in the live UI: `4a9a22bc-0e2d-48c5-8336-44011ba5f496`.
- Quality: **+71% relative improvement**, original text **7.0**, adaptive text **7.5**.
- Grade **C** to **B**. Percentile **9.3** to **24.6**.
- Screenshots: `09-weather-success-measure.png`, `10-weather-grade.png`.

These Adaption quality gains are dataset-curation scores. They are not the wildlife model score. `0.6279` is not an untouched test score.

## Names that do not say Beyond the Canopy

Uploaded source tables in this check were the `Beyond_the_Canopy_*.csv` files. Dashboard names below do not contain that project name. Descriptions are quoted from the live dashboard.

- `eco_profile_queries`: “This dataset contains prompt-completion pairs focused on summarizing ecological profiles, habitat expectations, and camera-trap traits for various...” The visible description does **not** say Beyond the Canopy.
- `karnataka_nilgiris_bird_profiles`: “This dataset contains ecological profiles for various bird species found in the Karnataka and Nilgiris landscapes, derived from the Beyond the Canopy projec...” Draft only.
- `nilgiris_weather_summaries`: “This dataset contains prompt-completion pairs that summarize daily weather observations from the Beyond the Canopy Nilgiris project. Each entry provides specific meteorological data, including mean, maximum, and minimum temperatures along with precipitation, for sites such as Ooty_Shola, Mudumalai, and Avalanche. The completions explicitly note that these values describe habitat conditions and do not indicate animal presence.”
- `modis_habitat_summaries`: “This dataset contains prompt-completion pairs summarizing MODIS MOD13Q1 vegetation index readings (NDVI and EVI) for specific wildlife habitat sites in India. Each entry provides the site name, date, seasonal context, scaled index value, and validity status derived from the Beyond th...” The visible dashboard text is truncated at “Beyond th”.
- `beyond_canopy_capture_summaries`: name uses `beyond_canopy`. Description: “This dataset contains structured summaries of camera-trap capture records from the Beyond the Canopy project across Southeast Asia. Each entry details...”

The two draft MODIS rows are named `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` and show description `—`.

Old dataset IDs `3c2ad452-09b2-458c-9f8c-2448fc8d7881` and `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb` were **not** shown on this live dashboard list.

## Disclosures kept with this evidence

- `0.6279` is not an untouched test score.
- `/api/drift` is 404.
- BirdNET ablation was not run.
- Working observations are practice data.
- Satellite habitat cannot detect animals.
- No new-species claims.
