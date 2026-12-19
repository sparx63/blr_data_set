# Flora of Kerala

Citizen-science plant observations downloaded from Kaggle on 19 December 2026.

Source page: https://www.kaggle.com/datasets/gowthamvkakkatteth/flora-of-kerala

Uploader: Gowtham V Kakkatteth. The page describes a personal field log of Kerala plants. The public Kaggle API returned the zip without an account. The website download URL was not used; other Kaggle dataset download URLs redirected to login.

Row counts checked with `csv.DictReader` on 19 December 2026:

- `my-observations.csv`: 384 observations, dates from 2025-08-08 to 2025-10-29, 254 current scientific names. Places are mostly Kochi, Ernakulam, and Alappuzha. No observation place string contained Nilgiris or Ooty.
- `plant_info.csv`: 251 species rows
- `district.geojson`: Kerala district boundaries. The dataset page credits this file to Sajjad Anwar, https://github.com/geohacker/kerala/tree/master/geojsons

License on the Kaggle page: Apache 2.0. Every observation row checked lists license `cc-by-sa`. Keep both notices when reusing the observations.

The page says the dataset is updated daily, so a later download may have more rows than this copy.
