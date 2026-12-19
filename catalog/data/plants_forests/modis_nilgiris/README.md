# MODIS NDVI and EVI for Nilgiris demo sites

`modis_nilgiris_ndvi_evi.csv` holds MOD13Q1 16-day NDVI and EVI for the six coordinates in `config.py`.

- Sites: Ooty_Shola, Avalanche, Mudumalai, Pykara, Coonoor, Sigur
- Dates: 2023-01-01 through 2026-11-17
- Rows: 1,080, all valid in this download
- `scaled_value` is the raw MODIS integer multiplied by 0.0001
- `india_season` uses the monsoon calendar: winter, summer, southwest monsoon, northeast monsoon

Source: ORNL DAAC MODIS web service, https://modis.ornl.gov/rst/api/v1/

These values describe vegetation at the demo sites. They are habitat context, matching the project note that satellite layers do not detect animals.
