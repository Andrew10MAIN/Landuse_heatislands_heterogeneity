# 24_field_to_constructed_area – field → built-up land and land surface temperature

Causal effect of converting farmland into built-up land on daytime land surface temperature (LST) in Poland, by building function (single-family housing, multi-family housing, industry, warehouses). Staggered difference-in-differences with Landsat 8/9 LST, 2013–2025, sites around Łódź, Warsaw, Kraków and Wrocław.

## Structure

```
24_field_to_constructed_area/
├── 01_data/
│   ├── raw/
│   │   ├── gee_detect/cities/     treated_<city>.gpkg (GEE detection, cached per city)
│   │   ├── function/              OSM PBF extracts per city, function_<city>.csv, function tables
│   │   ├── controls/              control candidates per city, control_verified.csv (GEE check)
│   │   ├── gee_panel/             panel_wide_*.parquet (annual GEE panel)
│   │   └── sites_panel.gpkg       treated + control sites in the panel
│   └── preprocessed/              panel_<study>.parquet/.csv – 4 analysis datasets
├── 02_repo/
│   ├── src/f2c/                   config, gee_common, detect, function_osm, classify, pipeline, analysis, closeup
│   ├── notebooks/                 00–05 (see below)
│   └── tests/                     offline logic tests (pytest)
└── 03_presentation/
    ├── 01_materials/              figures and tables per study, slides/ grids, README.md summary
    └── Field_to_builtup_LST_Poland.pptx
```

## Running

```bash
cd 02_repo
pip install -r requirements.txt
earthengine authenticate          # once
# set GEE_PROJECT in src/f2c/config.py (Cloud project registered in EE as noncommercial)
python -m pytest tests -q         # quick logic test
jupyter lab
```

1. **00_base_image_gee** – optional 30 m base image (raw Dynamic World / NDVI / CORINE bands) for faster detection.
2. **01_detect_sites_gee** – detection test for Łódź, then all cities.
3. **02a_function_lodz_pbf** – building function for the Łódź test from the local OSM PBF (02 is the older Overpass/BDOT version).
4. **03_pipeline_cities** – main pipeline: treated per city → function (OSM PBF) → controls (65% of each dataset, verified as fields in GEE) → annual panel 2013–2025 → 4 datasets with pre / construction / post dummies.
5. **04_replication_did** – parallel trends, TWFE DiD (S1–S4), Callaway–Sant'Anna, spatial placebo; writes everything to `03_presentation/01_materials`.
6. **05_slide_closeup_orthophoto** – close-up of selected sites on Esri World Imagery, coloured by surface heat excess; updates the picture in the presentation (needs internet + `contextily`).

## Key assumptions (change in `config.py`)

| Parameter | Value | Notes |
|---|---|---|
| field before | CORINE 2012 agricultural + NDVI p90 2013–15 ≥ 0.5 + DW 2016–17 grass/crops | DW starts mid-2015 |
| construction start | 2018–2024 | first year from which built+bare ≥ 0.5 persists |
| completion | ≤ 2024, persisting until 2026 | built ≥ 0.35 (not 0.5, so that housing estates with gardens are kept) |
| min / max area | 4 / 150 ha | ≥ several native 100 m TIRS pixels |
| function | dominant OSM function ≥ 60% of building footprint | OSM snapshot 1 Jan 2026 |
| controls | 250 m squares on OSM farmland/meadow, ≥ 300 m from buildings, field 2013–2026 | same city, 2–20 km |
| detection scale | 30 m, EPSG:2180 | Landsat grid, low EECU |

## Known limitations

* Dynamic World confuses buildings with PV farms, roads and construction sites → sites without buildings are excluded via OSM.
* Dynamic World detects construction start about one year late → anticipation spec S4 and base year −2.
* Landsat has no systematic night-time acquisitions → night LST would need MODIS (1 km), strongly diluted for 4–20 ha sites.
* Thermal resolution (100 m, resampled to 30 m) likely attenuates the effects for small sites.
