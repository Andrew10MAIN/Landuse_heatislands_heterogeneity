"""Central configuration for the field -> constructed area (f2c) project.

Edit GEE_PROJECT before running anything. All other values are sensible defaults
for the feasibility check (how many field->built cases do we get?).
"""
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths: repo lives in <project>/02_repo, data in <project>/01_data
# --------------------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = REPO_DIR.parent
DATA_DIR = PROJECT_DIR / "01_data"
RAW = DATA_DIR / "raw"
PREPROCESSED = DATA_DIR / "preprocessed"
PROCESSED = DATA_DIR / "processed"

RAW_DETECT = RAW / "gee_detect"          # candidates exported from GEE
RAW_FUNCTION = RAW / "function"          # OSM / BDOT10k caches + function tables
RAW_BDOT = RAW_FUNCTION / "bdot10k"      # downloaded BDOT10k zips (per powiat)
SITES_FINAL = RAW / "sites_final.gpkg"   # treated + control geometries used for the panel

# --------------------------------------------------------------------------------------
# Google Earth Engine
# --------------------------------------------------------------------------------------
GEE_PROJECT = "causal-ml-spillovers-empirical"      # <-- change (Cloud project registered for EE, noncommercial)
ASSET_FOLDER = f"projects/{GEE_PROJECT}/assets/f2c"

# --------------------------------------------------------------------------------------
# Time design
# --------------------------------------------------------------------------------------
FIRST_YEAR = 2013                        # Landsat 8 start -> first panel year
PRE_FIELD_YEARS_LANDSAT = (2013, 2014, 2015)   # field check before Dynamic World exists
PRE_FIELD_YEARS_DW = (2016, 2017)              # field check with Dynamic World
ONSET_MIN = 2018                         # construction may start from this year
COMPLETION_MAX = 2024                    # construction must be finished by this year
END_YEAR = 2026                          # last full season available (Dec 2026)
SEASON_MONTHS = (4, 10)                  # Apr-Oct composites for Dynamic World

# --------------------------------------------------------------------------------------
# Detection thresholds (Dynamic World mean class probabilities in the season)
# --------------------------------------------------------------------------------------
DETECT_SCALE = 30                        # m; Landsat grid size, also keeps EECU usage low
DETECT_CRS = "EPSG:2180"                 # PUWG 1992, metric CRS for Poland
DEV_THRESHOLD = 0.5                      # built + bare >= this -> "under development"
COMPLETE_BUILT_MIN = 0.35               # built prob >= this (or label built) -> "built"
                                         # (0.35, not 0.5, so single-family estates with
                                         # gardens are not lost)
PRE_BUILT_MAX = 0.15                    # built prob. must be below this in field years
PRE_NDVI_P90_MIN = 0.5                   # Landsat summer NDVI p90 in 2013-2015 (vegetated field)
FIELD_CLASSES_DW = (2, 4)                # DW labels: 2 = grass, 4 = crops
BUILT_CLASS_DW = 6
CLC2012_AGRI = (211, 244)                # CORINE 2012 agricultural classes range

MIN_AREA_HA = 4.0                        # >= ~4 native 100 m thermal pixels
MAX_AREA_HA = 150.0                      # drop huge multi-use zones
CONTROL_SQUARE_M = 250                   # control unit = 250 x 250 m square (6.25 ha)
CONTROL_MIN_DIST_BUILT_M = 300           # control square must be this far from any built pixel
CONTROL_POINTS_PER_CITY = 150            # candidate control squares sampled per city

# --------------------------------------------------------------------------------------
# Study region: buffers around Polish cities incl. suburban zones (name, lat, lon, radius_km).
# Big metros 30-40 km (suburbanisation ring), regional cities 15-20 km, others 10 km.
# Overlapping buffers (e.g. Silesia, Tricity) are de-duplicated after export.
# --------------------------------------------------------------------------------------
CITIES = [
    ("Warszawa", 52.2297, 21.0122, 40), ("Krakow", 50.0647, 19.9450, 30),
    ("Lodz", 51.7592, 19.4560, 30), ("Wroclaw", 51.1079, 17.0385, 30),
    ("Poznan", 52.4064, 16.9252, 30), ("Gdansk", 54.3520, 18.6466, 25),
    ("Szczecin", 53.4285, 14.5528, 20), ("Bydgoszcz", 53.1235, 18.0084, 20),
    ("Lublin", 51.2465, 22.5684, 20), ("Bialystok", 53.1325, 23.1688, 20),
    ("Katowice", 50.2649, 19.0238, 30), ("Gdynia", 54.5189, 18.5305, 18),
    ("Czestochowa", 50.8118, 19.1203, 15), ("Radom", 51.4027, 21.1471, 15),
    ("Rzeszow", 50.0412, 21.9991, 20), ("Torun", 53.0138, 18.5984, 15),
    ("Kielce", 50.8661, 20.6286, 15), ("Gliwice", 50.2945, 18.6714, 15),
    ("Olsztyn", 53.7784, 20.4801, 15), ("Bielsko-Biala", 49.8224, 19.0584, 15),
    ("Zielona Gora", 51.9356, 15.5062, 15), ("Rybnik", 50.0971, 18.5463, 10),
    ("Opole", 50.6751, 17.9213, 15), ("Tychy", 50.1352, 18.9668, 10),
    ("Gorzow Wlkp", 52.7368, 15.2288, 10), ("Elblag", 54.1561, 19.4045, 10),
    ("Plock", 52.5463, 19.7065, 10), ("Walbrzych", 50.7714, 16.2843, 10),
    ("Wloclawek", 52.6483, 19.0677, 10), ("Tarnow", 50.0121, 20.9858, 10),
    ("Koszalin", 54.1943, 16.1715, 10), ("Kalisz", 51.7611, 18.0910, 10),
    ("Legnica", 51.2070, 16.1553, 10), ("Grudziadz", 53.4837, 18.7536, 10),
    ("Slupsk", 54.4641, 17.0285, 10), ("Nowy Sacz", 49.6218, 20.6970, 10),
    ("Jelenia Gora", 50.9044, 15.7194, 10), ("Siedlce", 52.1676, 22.2902, 10),
    ("Konin", 52.2230, 18.2511, 10), ("Piotrkow Tryb", 51.4053, 19.7031, 10),
    ("Pila", 53.1514, 16.7378, 10), ("Lubin", 51.4010, 16.2015, 10),
    ("Gniezno", 52.5348, 17.5826, 10), ("Przemysl", 49.7838, 22.7678, 10),
    ("Suwalki", 54.1118, 22.9309, 10), ("Stargard", 53.3365, 15.0499, 10),
]

# Optional: scale all radii at once (area and EECU grow ~ scale^2)
RADIUS_SCALE = 1.0
CITIES = [(n, la, lo, r * RADIUS_SCALE) for n, la, lo, r in CITIES]

# --------------------------------------------------------------------------------------
# Function classification + selection
# --------------------------------------------------------------------------------------
# Local OSM snapshot (Geofabrik, 1 Jan 2026) from project 20_sct - used instead of Overpass
OSM_PBF = (PROJECT_DIR.parent / "20_sct" / "01_experimenting" / "01_data" / "07_osm_historic"
           / "poland-260101.osm.pbf")
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
OVERPASS_SLEEP_S = 1.5
# BDOT10k bulk download per powiat. {woj} = 2-digit TERYT, {pow} = 4-digit TERYT.
# If GUGiK changes the URL, only this template needs editing.
BDOT_URL_TEMPLATE = "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/SHP/{woj}/{pow}_SHP.zip"

TREATED_FUNCTIONS = ["residential_multi", "residential_single"]   # decided after notebook 02
MIN_FUNCTION_SHARE = 0.6                 # dominant function share of building footprint
MIN_BUILDING_COVER = 0.05                # building footprint / site area
N_TREATED = 100
N_CONTROL = 100
MATCH_MIN_KM, MATCH_MAX_KM = 2, 20       # control distance window from its treated site
RANDOM_SEED = 42
