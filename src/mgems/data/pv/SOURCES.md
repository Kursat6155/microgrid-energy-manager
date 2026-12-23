# PV data sources

The committed hourly PV series in `data/pv/` (mirrored as package data
in `src/mgems/data/pv/`) come from the **Open-Meteo historical weather
archive API** using the **ERA5** reanalysis model. They are not PVGIS
output.

- **Fetched:** 2026-12-23
- **Licence / attribution:** Open-Meteo historical weather API, licensed CC BY 4.0. Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use of this information.
- **Location:** latitude 44.41, longitude 8.93; fixed tilt 35 deg,
  azimuth 0 (south).
- **Variables:** hourly `global_tilted_irradiance` and `temperature_2m`
  in UTC for 2017-2019 (8760 rows per year).
- **Time labels:** Open-Meteo radiation values are the mean of the
  preceding hour; the series is shifted by one label so row `t` is the
  mean over `[t, t+1)` and `time` is the UTC hour start.
- **Conversion:** NOCT cell-temperature model with 14 % system loss and
  calibration factor 1.051015, computed by
  `tools/validate_pv_2020.py` as the ratio of the real PVGIS v5.3 Genova
  2020 annual yield to the uncalibrated 2020 model yield. See
  `results/pv_validation_2020.json` and `docs/01_model.md`.
- **Units:** `P_W` is AC output in W for 1 kWp.

`tools/fetch_pvgis.py` remains an optional alternative fetcher that
writes PVGIS output to different filenames (`pvgis_genova_<year>.csv`)
and does not overwrite these files.

## Files

### `genova_2017.csv` (year 2017)

- Request URL: <https://archive-api.open-meteo.com/v1/archive?latitude=44.41&longitude=8.93&start_date=2017-01-01&end_date=2018-01-01&hourly=global_tilted_irradiance%2Ctemperature_2m&tilt=35.0&azimuth=0&models=era5&timezone=UTC>
- Archive grid point reported: lat 44.5, lon 9.0
- Elevation (m): 27.0
- Rows: 8760

### `genova_2018.csv` (year 2018)

- Request URL: <https://archive-api.open-meteo.com/v1/archive?latitude=44.41&longitude=8.93&start_date=2018-01-01&end_date=2019-01-01&hourly=global_tilted_irradiance%2Ctemperature_2m&tilt=35.0&azimuth=0&models=era5&timezone=UTC>
- Archive grid point reported: lat 44.5, lon 9.0
- Elevation (m): 27.0
- Rows: 8760

### `genova_2019.csv` (year 2019)

- Request URL: <https://archive-api.open-meteo.com/v1/archive?latitude=44.41&longitude=8.93&start_date=2019-01-01&end_date=2020-01-01&hourly=global_tilted_irradiance%2Ctemperature_2m&tilt=35.0&azimuth=0&models=era5&timezone=UTC>
- Archive grid point reported: lat 44.5, lon 9.0
- Elevation (m): 27.0
- Rows: 8760
