# Beyond the Canopy — Data Audit Report

> **PROXY DATA NOTICE:** This audit was generated on the baseline public proxy pack (`ESC-50` + `Caltech Camera Traps` subset). Sensor pairs are label-joined and GPS sites are synthetic demo assignments.
- **Dataset Label:** `PROXY_PUBLIC_PACK (ESC-50 + Caltech Camera Traps)`
- **Source Root:** `C:\Users\Bharaath\OneDrive\Desktop\promptwars\blr_data_set\data\raw\working`
- **Total Candidate Media Rows:** `548`
- **Exact Duplicate Content Hashes:** `0`
- **Near-Duplicate Image Pairs (aHash):** `23`
- **Annotation Conflicts (same file hash, different labels):** `0`
- **Files Without Label:** `0`
- **Table Rows Without Existing File:** `0`

## Per-Modality Integrity & Statistics

| Modality | Count | Readable | Corrupt | Key Stats / Suspicious Items |
|---|---:|---:|---:|---|
| `audio` | 368 | 368 | 0 | SR={44100: 368}, dur_med=5.0s, silent=2 |
| `image` | 180 | 180 | 0 | top_res=['2048x1494', '2048x1536'], blur_med=330.815, black=0, white=0 |
| `video` | 0 | 0 | 0 | dur_med=n/a |

## Missing Metadata Rates (%)

- `species_raw`: **0.0%**
- `site`: **0.0%**
- `device`: **0.0%**
- `timestamp`: **0.0%**
- `habitat`: **0.0%**
- `elevation`: **0.0%**

## Label Distribution

| Label | Count |
|---|---:|
| `noise` | 210 |
| `dog` | 33 |
| `cat` | 33 |
| `raccoon` | 18 |
| `opossum` | 18 |
| `bobcat` | 18 |
| `deer` | 18 |
| `coyote` | 18 |
| `fox` | 18 |
| `bird` | 18 |
| `chirping_birds` | 16 |
| `crow` | 16 |
| `sheep` | 16 |
| `frog` | 16 |
| `cow` | 16 |
| `insects` | 16 |
| `hen` | 16 |
| `pig` | 16 |
| `rooster` | 16 |
| `conflict` | 2 |
