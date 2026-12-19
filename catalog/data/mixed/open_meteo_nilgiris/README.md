# Open-Meteo Nilgiris daily sample

Daily temperature and precipitation for the six Nilgiris demo sites, downloaded from the Open-Meteo Historical Weather API on 19 December 2026.

API docs: https://open-meteo.com/en/docs
Elevation docs: https://open-meteo.com/en/docs/elevation-api
License: https://open-meteo.com/en/license

Sites match `config.py`: Ooty Shola, Avalanche, Mudumalai, Pykara, Coonoor, and Sigur.

`open_meteo_nilgiris_2024_daily.csv` has 2,196 rows: 366 days in 2024 for each of the six sites. Columns include requested coordinates, grid coordinates, elevation in metres, date, daily mean/max/min temperature, and precipitation sum.

Elevation returned by the API for the requested coordinates: Ooty Shola 2235 m, Avalanche 2034 m, Mudumalai 922 m, Pykara 2068 m, Coonoor 1830 m, Sigur 1485 m. The elevation API documentation says those values come from Copernicus DEM GLO-90, not from SRTM.

License: Open-Meteo API data are offered under CC BY 4.0. Attribute Open-Meteo and the underlying weather and elevation sources.

Citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo. https://doi.org/10.5281/ZENODO.7970649
