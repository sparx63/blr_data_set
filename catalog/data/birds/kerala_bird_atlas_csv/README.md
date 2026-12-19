# Kerala Bird Atlas CSV conversion

CSV conversion of the Kerala Bird Atlas 2015-2020 tables, downloaded from Kaggle on 19 December 2026.

Source page: https://www.kaggle.com/datasets/jishnukoliyadan/kerala-bird-atlas-20152020

Uploader: Jishnu. The page states that the original author files are `.rds` and that these CSVs were converted from those files. The publisher archive remains Dryad: https://doi.org/10.5061/dryad.zpc866t8g

The public Kaggle API returned the zip without an account. The website download URL redirected to a login page. The RDS files from the same zip were not stored here.

Row counts checked with `csv.DictReader` on 19 December 2026:

- `kba_data.csv`: 300,882 records, dates from 2015-07-16 to 2020-09-13, Dry 169,704 and Wet 131,178, 492 common names, 24,497 lists, 14 districts
- `kba_names.csv`: 492 rows
- `kba_species.details.csv`: 361 species, including 33 Western Ghats endemics; resident status 249 resident, 111 winter migrant, 1 summer migrant

License: CC0, as stated on the Kaggle page and on Dryad.

Citation for the atlas data: Jha, A., Nameer, P. O., and Praveen, J. Kerala Bird Atlas 2015-2020. Dryad. https://doi.org/10.5061/dryad.zpc866t8g
