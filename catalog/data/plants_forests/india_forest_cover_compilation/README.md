# India forest cover compilation

Secondary compilation of India forest-cover figures, downloaded from Kaggle on 19 December 2026.

Source page: https://www.kaggle.com/datasets/pritish509/india-forest-cover

Uploader: Pritish Dugar. The page title is India Forest Cover & Reforestation 1987-2036. The page describes official FSI, satellite, and policy tables. This is not an original Forest Survey of India publication.

The public Kaggle API returned the zip without an account.

Counts checked on 19 December 2026:

- `01_fsi_national_forest_cover.csv`: 18 report rows, 1987 through 2023. The 2009 row is marked `UNVERIFIED`. Several later rows are marked secondary compilations.
- `02_fsi_state_forest_cover.csv`: 36 state rows. Kerala 2023 forest cover 22,059.36 sq km; Tamil Nadu 26,450.22 sq km.
- Other CSVs cover mangroves, quality indicators, Global Forest Watch loss, FAO figures, diversion, Green India Mission audit notes, a policy timeline, sources, and state risk flags.
- `13_india_states_boundaries.geojson`:  state polygons. The dataset page says these come from a community shapefile, not Survey of India.

Use `12_sources.csv` and the Forest Survey of India reports when citing a figure. Prefer the catalogued ISFR 2023 PDF for the official assessment.

License on the Kaggle page: MIT. The page also asks users to credit the original sources.
