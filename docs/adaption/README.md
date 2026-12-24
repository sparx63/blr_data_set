# Adaption web-app evidence (`docs/adaption/`)

These notes record only what the logged-in Adaption UI showed on 24 Dec 2026. Screenshots are in [`screenshots/`](./screenshots/). No screenshot was fabricated.

## Account

- Firefox was logged into `https://adaptionlabs.ai/app` as **Mithul**.
- The dashboard greeting read “Welcome back, Mithul!”.
- Plans & Credits showed the **Free** plan as the current plan.
- No payment, upgrade, or checkout was completed.

## Credit balance

| When | Balance shown | Screenshot |
|---|---|---|
| Before the first job in this credit run | 1,000 Credits | `screenshots/01-balance-before-1000.png` |
| After the camera-trap trait launch, before this continuation’s later jobs | 232 Credits | `screenshots/02-balance-after-traits-232.png` |
| After `beyond_canopy_capture_summaries` launched | 134 Credits | `screenshots/05-balance-after-capture-134.png` |
| After `modis_habitat_summaries` launched | 59 Credits | `screenshots/08-balance-after-modis-59.png` |
| After `nilgiris_weather_summaries` launched | 37 Credits | `screenshots/11-balance-after-weather-37.png` |
| After `eco_profile_queries` launched | 0 Credits | `screenshots/16-balance-after-species-0.png` |
| Final recheck | 0 Credits | `screenshots/17-balance-final-0.png` |

The 1,000 starting credits were used up. The leftover balance is **0**. Observation metadata was not launched because the balance was already 0.

## Jobs launched in the continuation that started from 232 credits

Quoted cost was read from the launch summary before each launch.

| Dataset name shown | Quoted cost | Balance before | Balance after | Launch screenshot |
|---|---|---|---|---|
| `beyond_canopy_capture_summaries` | 98 credits (Adapt 46 for 4,554 rows, Expand 52) | 232 | 134 | `screenshots/03-capture-quote-98.png`, `screenshots/04-capture-launched.png` |
| `modis_habitat_summaries` | 75 credits (Adapt 11 for 1,080 rows, Expand 64) | 134 | 59 | `screenshots/06-modis-quote-75.png`, `screenshots/07-modis-launched.png` |
| `nilgiris_weather_summaries` | 22 credits (Adapt 22 for 2,196 rows) | 59 | 37 | `screenshots/09-weather-quote-22.png`, `screenshots/10-weather-launched.png` |
| `eco_profile_queries` | 37 credits (Adapt 1 for 81 rows, Expand 36 for 1,200 + 1,200 + 1,200) | 37 | 0 | `screenshots/14-species-quote-37.png`, `screenshots/15-species-launched.png` |

Before launch, `eco_profile_queries` evaluation showed dataset size 81 rows, quality score 4 out of 10, grade D, and percentile 7.6% (`screenshots/13-species-evaluation-before.png`). The mapping preview showed Tamil Nadu / Nilgiris bird and habitat text from the Beyond the Canopy species-habitat table (`screenshots/12-species-mapping.png`).

A default species expand quote had said “You need 165 more credits” while the balance was 37. Expand counts were lowered, then set so the quoted cost equalled the remaining 37 credits.

## Dashboard list after the balance reached 0

Page 1, screenshots `18-dashboard-final-top.png` and `19-dashboard-final-lower.png`:

| Name shown | Adaptive Data status | Gain shown |
|---|---|---|
| `eco_profile_queries` | Running | — |
| `karnataka_nilgiris_bird_profiles` | Recipe Selection | not launched; Create was disabled |
| `nilgiris_weather_summaries` | Running | 71% |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | Data Configuration | not launched |
| `Beyond_the_Canopy_nilgiris_modis_habitat_cards.csv` | Data Configuration | not launched |
| `modis_habitat_summaries` | Running | — |
| `beyond_canopy_capture_summaries` | Running | — |
| `Beyond the Canopy camera trap traits` | Running | — |
| `Beyond the Canopy Kerala Bird Atlas` | Running | — |
| `Beyond the Canopy Kerala bird profiles` | Running | — |

Page 2, screenshot `20-dashboard-page2-tn-success.png`:

| Name shown | Adaptive Data status | Gain shown |
|---|---|---|
| `Beyond the Canopy TN Nilgiris bird profiles` | Success | 87.5% |

Several launched names do not start with `Beyond the Canopy`. Their descriptions, where shown, say the rows come from the Beyond the Canopy project.

## Quality shown on Measure pages

`Beyond the Canopy TN Nilgiris bird profiles` (`screenshots/21-tn-measure.png`, `screenshots/22-tn-quality-before-after.png`):

- Status label on the dataset page: Adapted
- Dataset size: 435 rows
- Dataset ID shown: `59acc5ae-9e67-4fa5-9486-e8d774da7fb6`
- Prompt length 55 words, completion length 69 words
- +87.5% relative improvement
- Original text 4.0, Adaptive text 7.5
- Grade Before D, After B
- Percentile Before 7.7, After 24.6

`nilgiris_weather_summaries` (`screenshots/23-weather-measure.png`, `screenshots/24-weather-quality-before-after.png`):

- Status label on the dataset page: Adapted
- Adapted version dropdown: 2,196 rows; dataset size field: 1,000 rows
- Dataset ID shown: `4a9a22bc-0e2d-48c5-8336-44011ba5f496`
- Prompt length 13 words, completion length 33 words
- +71% relative improvement
- Original text 7.0, Adaptive text 7.5
- Grade Before C, After B
- Percentile Before 9.3, After 24.6
- The dashboard list still showed this dataset as Running when the Measure page already showed the gain.

The View tab did not open after two clicks, so curated output rows were not captured.

## What this login did not show

The dashboard and dataset pages opened in this session did not show dataset IDs `3c2ad452-09b2-458c-9f8c-2448fc8d7881` or `b7ea83f1-bdc2-4f29-8d10-b201bacb53fb`. Those IDs remain usage-log records only. They are not claimed here as datasets of this logged-in Mithul Free account.

The earlier 20 Dec usage-log scores (`4.0` Grade D to `7.7` Grade B, `+92.5%`) are separate from the web-app scores above. Live `/api/adaption` still serves that usage-log record. The Adaption evaluation endpoint returned `404` on the 23 Dec re-query.

## Slides PDF

The updated public slides PDF is `https://drive.google.com/file/d/1tmXSVvXMAJfAUySqk7Y7ENYrRBMoAT6J/view?usp=sharing`. Anyone with the link can read it. The earlier file id `1yyf85c8bz4FkfC8ZQX-JSf6whO-cCPBM` could not be overwritten in place, so that older link still serves the previous PDF.

## Earlier checklist

See [CHECKLIST.md](./CHECKLIST.md).
