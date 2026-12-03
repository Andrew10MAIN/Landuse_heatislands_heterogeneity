"""Building function of a site from BDOT10k (GUGiK open data, bulk download per powiat).

Layer used: BUBD_A (budynki). Function taken from FUNOGBUD / FUNSZCZ / X_KOD columns
(whatever is present - column names are matched case-insensitively and printed).
Note: BDOT10k is updated with a lag, so the newest estates may be missing -> OSM fills in.
"""
import time
import zipfile
from pathlib import Path

import requests

from . import config as C

FUNC_COLS = ["FUNOGBUD", "FUNSZCZ", "FUNKCJAOGOLNABUDYNKU", "FUNKCJASZCZEGOLOWABUDYNKU",
             "X_KOD", "RODZAJ"]

# BUBD X_KOD codes (BDOT10k schema 2021) -> category; used only if text is missing
XKOD_MAP = {
    "BUBD01": "residential_single", "BUBD02": "residential_single",
    "BUBD03": "residential_multi", "BUBD04": "residential_multi",
    "BUBD05": "commercial", "BUBD06": "commercial", "BUBD07": "office",
    "BUBD08": "commercial", "BUBD09": "other", "BUBD10": "other",
    "BUBD11": "industrial", "BUBD12": "warehouse_logistics",
    "BUBD13": "public", "BUBD14": "public", "BUBD15": "public", "BUBD16": "public",
    "BUBD17": "public", "BUBD18": "agricultural", "BUBD19": "public",
    "BUBD20": "other", "BUBD21": "other",
}

KEYWORDS = [  # (substring in lowercased function text, category) - first match wins
    ("trzech i więcej mieszka", "residential_multi"), ("wielorodzin", "residential_multi"),
    ("zbiorowego zamieszkania", "residential_multi"),
    ("jednorodzin", "residential_single"), ("dwóch mieszka", "residential_single"),
    ("niemieszkal", None),            # "pozostałe niemieszkalne" -> continue matching
    ("przemysł", "industrial"),
    ("magazyn", "warehouse_logistics"), ("silos", "warehouse_logistics"),
    ("zbiornik", "warehouse_logistics"),
    ("biur", "office"),
    ("handlow", "commercial"), ("hotel", "commercial"), ("zakwaterowania", "commercial"),
    ("szkół", "public"), ("szkol", "public"), ("oświat", "public"), ("szpital", "public"),
    ("opieki zdrow", "public"), ("kultur", "public"), ("muze", "public"),
    ("bibliot", "public"), ("kultu religijnego", "public"), ("sport", "public"),
    ("gospodarstw rolnych", "agricultural"), ("rolnicz", "agricultural"),
    ("garaż", "other"), ("transport", "other"), ("łącznoś", "other"),
    ("mieszkaln", "residential_multi"),
    ("pozostał", "other"),
]


def classify_bdot(text: str, xkod: str | None = None) -> str:
    # "niemieszkalne" contains "mieszkal" -> neutralise it before keyword matching
    t = (text or "").lower().replace("niemieszkal", "#nonres#")
    for kw, cat in KEYWORDS:
        if kw in t and cat is not None:
            return cat
    if xkod and str(xkod).upper()[:6] in XKOD_MAP:
        return XKOD_MAP[str(xkod).upper()[:6]]
    return "unknown"


def download_powiat(pow_terc: str, out_dir: Path = C.RAW_BDOT, retries: int = 3) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{pow_terc}_SHP.zip"
    if f.exists() and f.stat().st_size > 0:
        return f
    url = C.BDOT_URL_TEMPLATE.format(woj=pow_terc[:2], pow=pow_terc)
    for a in range(retries):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                if r.status_code == 404:
                    print(f"[BDOT] 404 for {url} - check BDOT_URL_TEMPLATE")
                    return None
                r.raise_for_status()
                tmp = f.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                tmp.rename(f)
                return f
        except Exception as e:
            print(f"[BDOT] {pow_terc} attempt {a + 1}: {e}")
            time.sleep(10 * (a + 1))
    return None


def read_buildings(zip_path: Path, bbox_2180=None):
    """Reads BUBD_A from the powiat zip (handles one level of nested zips)."""
    import geopandas as gpd
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        shp = [n for n in names if n.upper().endswith("BUBD_A.SHP")]
        if not shp:
            nested = [n for n in names if n.lower().endswith(".zip")]
            ex_dir = zip_path.with_suffix("")
            for n in nested:
                z.extract(n, ex_dir)
            for n in nested:
                with zipfile.ZipFile(ex_dir / n) as z2:
                    s2 = [m for m in z2.namelist() if m.upper().endswith("BUBD_A.SHP")]
                    if s2:
                        return gpd.read_file(f"zip://{ex_dir / n}!{s2[0]}", bbox=bbox_2180)
            raise FileNotFoundError(f"No BUBD_A.shp in {zip_path}")
    return gpd.read_file(f"zip://{zip_path}!{shp[0]}", bbox=bbox_2180)


def categorise_buildings(bud):
    cols = {c.upper(): c for c in bud.columns}
    text_cols = [cols[c] for c in FUNC_COLS if c in cols and c != "X_KOD"]
    xcol = cols.get("X_KOD")
    if not text_cols and xcol is None:
        print("[BDOT] No function columns found. Columns:", list(bud.columns))
    text = bud[text_cols].astype(str).agg(" ".join, axis=1) if text_cols else ""
    bud = bud.copy()
    bud["category"] = [classify_bdot(t if text_cols else "", bud[xcol].iloc[i] if xcol else None)
                       for i, t in enumerate(text if text_cols else [""] * len(bud))]
    return bud


def summarise_sites_bdot(sites_2180, bud) -> dict:
    """{site_id: {bdot_<cat>_m2: area}} for sites (GeoDataFrame EPSG:2180, col site_id)."""
    import geopandas as gpd
    from .function_osm import CATEGORIES
    bud = bud.to_crs(2180)
    res = {sid: {f"bdot_{c}_m2": 0.0 for c in CATEGORIES} | {"bdot_n_buildings": 0}
           for sid in sites_2180["site_id"]}
    if bud.empty:
        return res
    inter = gpd.overlay(bud[["category", "geometry"]], sites_2180[["site_id", "geometry"]],
                        how="intersection", keep_geom_type=True)
    inter["a"] = inter.area
    for (sid, cat), a in inter.groupby(["site_id", "category"])["a"].sum().items():
        res[sid][f"bdot_{cat}_m2"] += a
    for sid, n in inter.groupby("site_id").size().items():
        res[sid]["bdot_n_buildings"] = int(n)
    return res
