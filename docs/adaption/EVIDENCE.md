# Adaption live-account evidence (24 Dec 2026)

Verified from the logged-in Adaption Firefox session for account **Mithul**. No new Adaption job was started. Draft rows were left as drafts. No payment or checkout was opened.

## Plan and credits

- Plan shown: **Free** (`$0`, current plan).
- Starting balance from the earlier plans screenshot: **1,000 credits** (`00-plans-balance-before-1000.png`).
- Live ending balance on this check: **0 credits** (`02-plans-balance-0.png`). A later recheck of the same Plans page still showed **0 Credits**.
- Free plan screenshot: `01-plans-free.png`.

## Dashboard list

Dashboard page 1 of 2 and page 2 of 2 were captured live (`03-dashboard-page1-top.png`, `04-dashboard-page1-bottom.png`, `05-dashboard-page2.png`).

| Name | Versions | Status | Gain |
|---|---|---|---|
| `eco_profile_queries` | 2 versions | Running | — |
| `karnataka_nilgiris_bird_profiles` | not shown | Recipe Selection (draft, not launched) | not shown |
| `nilgiris_weather_summaries` | 2 versions | Running | 71% |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | not shown | Data Configuration (draft) | not shown |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | not shown | Data Configuration (draft) | not shown |
| `modis_habitat_summaries` | 2 versions | Running | — |
| `beyond_canopy_capture_summaries` | 2 versions | Running | — |
| `Beyond the Canopy camera trap traits` | 2 versions | Running | — |
| `Beyond the Canopy Kerala Bird Atlas` | 2 versions | Running | — |
| `Beyond the Canopy Kerala bird profiles` | 2 versions | Running | — |
| `Beyond the Canopy TN Nilgiris bird profiles` | 2 versions | Success | 87.5% |

No failed status was shown. Several launched runs were still **Running**. A later dashboard recheck still showed the same names, statuses, and Gains, including TN Nilgiris bird profiles as Success with Gain 87.5%.

## Success view

`Beyond the Canopy TN Nilgiris bird profiles` was opened from the dashboard View link.

- Adapted, 12/24/26, 435 rows.
- Dataset ID shown in the live UI: `59acc5ae-9e67-4fa5-9486-e8d774da7fb6`.
- Quality: **+87.5% relative improvement**, original text **4.0**, adaptive text **7.5**.
- Grade **D** to **B**. Percentile **7.7** to **24.6**.
- Screenshots: `06-tn-success-measure.png`, `07-tn-quality-grade.png`, `08-tn-measure-reconfirm.png`.

This Adaption quality gain is a dataset-curation score. It is not the wildlife model score. `0.6279` is not an untouched test score.

## Weather view while still Running

The dashboard still showed `nilgiris_weather_summaries` as **Running**, with Gain **71%**. View was opened and the Measure page showed quality numbers. That dashboard status was still Running, so this is not recorded as a Success row.

- Adapted, 12/24/26, 1,000 rows.
- Dataset ID shown in the live UI: `4a9a22bc-0e2d-48c5-8336-44011ba5f496`.
- Quality: **+71% relative improvement**, original text **7.0**, adaptive text **7.5**.
- Grade **C** to **B**. Percentile **9.3** to **24.6**.
- Screenshots: `09-weather-running-quality.png`, `10-weather-grade.png`.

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
