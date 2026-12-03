"""End-to-end pipeline for notebooks/03_pipeline_cities.ipynb.

Steps (every step is cached on disk, so re-running a cell only computes what is missing):
  1. treated polygons per city      -> 01_data/raw/gee_detect/cities/treated_<city>.gpkg
  2. OSM extract per city (PBF)     -> 01_data/raw/function/osm_city/osm_<city>.parquet
     function of each treated site  -> 01_data/raw/function/function_<city>.csv
  3. control candidates from OSM fields (farmland/meadow, >= 300 m from buildings)
                                    -> 01_data/raw/controls/control_candidates_<city>.gpkg
     GEE check that they were fields 2013-2026 -> 01_data/raw/controls/control_verified.csv
  4. annual GEE panel (Landsat LST day, ERA5, terrain) -> 01_data/raw/gee_panel/*.parquet
  5. 4 datasets (single-family, multi-family, industry, warehouses)
                                    -> 01_data/preprocessed/panel_<function>.parquet/.csv
"""
import hashlib
import math
import re

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point

from . import classify as K
from . import config as C
from . import detect as D
from .function_osm import PBF_TAGS, load_osm_from_pbf, summarise_sites_osm_gdf
from .gee_common import dem, dw_year, fc_to_gdf, find_active_task, landsat_col, wait_tasks

import time


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


CITY_DIR = C.RAW_DETECT / "cities"
OSM_CITY_DIR = C.RAW_FUNCTION / "osm_city"
CTRL_DIR = C.RAW / "controls"
PANEL_RAW = C.RAW / "gee_panel"

PANEL_YEARS = list(range(2013, 2026))          # 2013-2025
CONTROL_SHARE = 0.65                           # controls = 65% of each dataset, treated 35%
CONTROL_RATIO = CONTROL_SHARE / (1 - CONTROL_SHARE)   # controls per treated site (~1.86)
DATASETS = {                                   # function key -> dataset (file) name
    "residential_single": "single_family",
    "residential_multi": "multi_family",
    "industrial": "industry",
    "warehouse_logistics": "warehouses",
}
FIELD_LANDUSE = {"farmland", "meadow"}
BUILT_LANDUSE = {"residential", "industrial", "commercial", "retail", "construction", "railway",
                 "garages", "brownfield", "military", "quarry", "landfill", "education",
                 "farmyard", "religious", "cemetery"}
CITY_TAGS = {k: v for k, v in PBF_TAGS.items() if k not in ("admin_level", "teryt:terc")}


def city_by_name(names):
    d = {c[0]: c for c in C.CITIES}
    missing = [n for n in names if n not in d]
    if missing:
        raise KeyError(f"Not in config.CITIES: {missing}")
    return [d[n] for n in names]


def city_buffer(city):
    name, lat, lon, r = city
    return gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(2180).buffer(r * 1000).iloc[0]


# ======================================================================================
# 1. Treated polygons per city (cached forever once downloaded)
# ======================================================================================
def _treated_file(slug):
    return CITY_DIR / f"treated_{slug}.gpkg"


def _empty_marker(slug):
    return CITY_DIR / f"treated_{slug}.empty"


def city_done(slug):
    return _treated_file(slug).exists() or _empty_marker(slug).exists()


def _save_city(g, slug):
    CITY_DIR.mkdir(parents=True, exist_ok=True)
    if g is None or len(g) == 0:
        _empty_marker(slug).write_text("no treated sites")
        print(f"  {slug}: 0 treated sites")
        return
    g = g.copy()
    g["cand_id"] = [f"{slug}_T{i:04d}" for i in range(len(g))]
    g["city_slug"] = slug
    g.to_file(_treated_file(slug), driver="GPKG")
    print(f"  {slug}: {len(g)} treated sites saved -> {_treated_file(slug).name}")


def _asset_exists(aid):
    try:
        ee.data.getAsset(aid)
        return True
    except Exception:
        return False


def migrate_lodz():
    """Re-uses the Łódź test result (lodz_treated_candidates.gpkg) if present."""
    old = C.RAW_DETECT / "lodz_treated_candidates.gpkg"
    if not city_done("lodz") and old.exists():
        _save_city(gpd.read_file(old), "lodz")


def download_treated(cities, wait: bool = True):
    """Downloads treated polygons only for cities that are not on disk yet.
    Order: local file -> existing GEE asset -> new GEE export task."""
    migrate_lodz()
    todo = [c for c in cities if not city_done(D.slug(c[0]))]
    for c in cities:
        if c not in todo:
            print(f"  {D.slug(c[0])}: cached")
    compute = []
    for c in todo:
        s = D.slug(c[0]); aid = f"{C.ASSET_FOLDER}/treated_{s}"
        if _asset_exists(aid):
            print(f"  {s}: asset exists in GEE -> downloading")
            _save_city(D.clean_treated(fc_to_gdf(ee.FeatureCollection(aid))), s)
        else:
            compute.append(c)
    running = {}
    for c in compute:
        t = find_active_task(f"f2c_treated_{D.slug(c[0])}")
        if t is not None:
            running[c[0]] = t
            log(f"  {D.slug(c[0])}: detection already running in GEE ({t.id}) - re-attaching")
    to_start = [c for c in compute if c[0] not in running]
    if compute:
        tasks = list(running.values())
        if to_start:
            tasks += D.start_detection_tasks(cities=to_start, controls=False, overwrite=True)
        if not wait:
            return tasks
        wait_tasks(tasks, poll_s=60)
        for c in compute:
            s = D.slug(c[0]); aid = f"{C.ASSET_FOLDER}/treated_{s}"
            if _asset_exists(aid):
                _save_city(D.clean_treated(fc_to_gdf(ee.FeatureCollection(aid))), s)
            else:
                print(f"  {s}: task failed - see messages above; re-run the cell to retry")
    return load_treated(cities)


def load_treated(cities):
    parts = [gpd.read_file(_treated_file(D.slug(c[0]))) for c in cities
             if _treated_file(D.slug(c[0])).exists()]
    if not parts:
        return gpd.GeoDataFrame(columns=["cand_id", "geometry"], geometry="geometry", crs=4326)
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=4326)
    return D.dedupe_sites(g)          # overlapping buffers (Silesia, Tricity)


# ======================================================================================
# 2. OSM per city (one PBF pass for all missing cities) + function of treated sites
# ======================================================================================
def _osm_file(slug):
    return OSM_CITY_DIR / f"osm_{slug}.parquet"


def load_osm_cities(cities):
    """Reads the PBF once for all cities whose extract is missing, saves one file per city."""
    OSM_CITY_DIR.mkdir(parents=True, exist_ok=True)
    missing = [c for c in cities if not _osm_file(D.slug(c[0])).exists()]
    if missing:
        names = ",".join(D.slug(c[0]) for c in missing)
        print(f"Reading OSM PBF for: {names} (first time ~10-30 min)")
        area = gpd.GeoSeries([city_buffer(c) for c in missing], crs=2180).to_crs(4326).union_all()
        tmp = OSM_CITY_DIR / f"_tmp_{hashlib.md5(names.encode()).hexdigest()[:8]}.parquet"
        osm = load_osm_from_pbf(None, cache=tmp, area=area, tags=CITY_TAGS).to_crs(2180)
        for c in missing:
            buf = city_buffer(c)
            idx = np.unique(osm.sindex.query(buf, predicate="intersects"))
            osm.iloc[idx].to_crs(4326).to_parquet(_osm_file(D.slug(c[0])))
            print(f"  {D.slug(c[0])}: {len(idx):,} OSM polygons")
        tmp.unlink(missing_ok=True)
    return {D.slug(c[0]): gpd.read_parquet(_osm_file(D.slug(c[0]))) for c in cities}


def function_for_cities(treated, osm_by_city):
    """Dominant function per treated site (cached per city). Sites with no OSM info are kept
    with function 'no_buildings' / None and later skipped from the datasets."""
    out = []
    for slug, grp in treated.groupby("city_slug"):
        f = C.RAW_FUNCTION / f"function_{slug}.csv"
        if f.exists():
            dom = pd.read_csv(f)
            if set(grp["cand_id"]) <= set(dom["cand_id"]):
                out.append(dom); continue
        osm = summarise_sites_osm_gdf(grp, osm_by_city[slug])
        dom = K.dominant_function(osm, grp)
        dom = dom.merge(osm[["cand_id", "osm_n_buildings"]], on="cand_id", how="left")
        f.parent.mkdir(parents=True, exist_ok=True)
        dom.to_csv(f, index=False)
        out.append(dom)
    dom = pd.concat(out, ignore_index=True)
    return K.add_function_group(treated.merge(dom, on="cand_id", how="left"))


# ======================================================================================
# 3. Controls: OSM fields in post (2026 snapshot) -> GEE check they were fields 2013-2026
# ======================================================================================
def _ctrl_file(slug):
    return CTRL_DIR / f"control_candidates_{slug}.gpkg"


def control_candidates_city(city, osm, treated_city, square_m=C.CONTROL_SQUARE_M,
                            min_dist_m=C.CONTROL_MIN_DIST_BUILT_M):
    """Grid of square_m cells lying entirely inside one OSM farmland/meadow polygon and
    >= min_dist_m from any OSM building, built-up landuse or treated site."""
    slug = D.slug(city[0])
    f = _ctrl_file(slug)
    if f.exists():
        return gpd.read_file(f)
    o = osm.to_crs(2180)
    is_b = o["building"].notna()
    fields = o[~is_b & o["landuse"].isin(FIELD_LANDUSE)].geometry.values
    built = np.concatenate([o[is_b].geometry.values,
                            o[~is_b & o["landuse"].isin(BUILT_LANDUSE)].geometry.values,
                            treated_city.to_crs(2180).geometry.values])
    buf = city_buffer(city)
    minx, miny, maxx, maxy = buf.bounds
    xs, ys = np.meshgrid(np.arange(minx, maxx, square_m), np.arange(miny, maxy, square_m))
    cells = shapely.box(xs.ravel(), ys.ravel(), xs.ravel() + square_m, ys.ravel() + square_m)
    shapely.prepare(buf)
    cells = cells[shapely.within(cells, buf)]
    in_field = np.unique(shapely.STRtree(fields).query(cells, predicate="within")[0]) \
        if len(fields) else np.array([], dtype=int)
    cells = cells[in_field]
    if len(built) and len(cells):
        near = np.unique(shapely.STRtree(built).query(cells, predicate="dwithin",
                                                      distance=min_dist_m)[0])
        cells = np.delete(cells, near)
    g = gpd.GeoDataFrame({"ctrl_id": [f"{slug}_C{i:05d}" for i in range(len(cells))],
                          "city": city[0], "city_slug": slug,
                          "area_ha": square_m ** 2 / 1e4}, geometry=cells, crs=2180).to_crs(4326)
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    if len(g):
        g.to_file(f, driver="GPKG")
    print(f"  {slug}: {len(g):,} control candidate squares")
    return g


def _haversine_km(lat1, lon1, lat2, lon2):
    return K._haversine_km(lat1, lon1, lat2, lon2)


def pick_controls(treated, cands, n, exclude=(), seed=C.RANDOM_SEED):
    """Round-robin nearest-neighbour picking: each treated site in turn takes its nearest
    unused candidate from the same city within MATCH_MIN_KM..MATCH_MAX_KM, until n picked."""
    if n <= 0 or cands.empty or treated.empty:
        return cands.iloc[0:0].assign(matched_to=None, match_dist_km=np.nan)
    rng = np.random.default_rng(seed)
    tc = treated.geometry.to_crs(2180).centroid.to_crs(4326)
    cc = cands.geometry.to_crs(2180).centroid.to_crs(4326)
    cx, cy = cc.x.to_numpy(), cc.y.to_numpy()
    ccity = cands["city_slug"].to_numpy()
    used = set(exclude)
    avail = np.array([cid not in used for cid in cands["ctrl_id"]])
    order = rng.permutation(len(treated))
    picks, matched, dists = [], [], []
    stalled = 0
    while len(picks) < n and stalled < len(order):
        stalled = 0
        for i in order:
            if len(picks) >= n:
                break
            d = _haversine_km(tc.y.iloc[i], tc.x.iloc[i], cy, cx)
            ok = avail & (ccity == treated["city_slug"].iloc[i]) \
                & (d >= C.MATCH_MIN_KM) & (d <= C.MATCH_MAX_KM)
            if not ok.any():
                stalled += 1
                continue
            j = int(np.argmin(np.where(ok, d, np.inf)))
            avail[j] = False
            picks.append(j); matched.append(treated["cand_id"].iloc[i]); dists.append(d[j])
        if stalled == len(order):
            break
    out = cands.iloc[picks].copy()
    out["matched_to"] = matched
    out["match_dist_km"] = dists
    return out.reset_index(drop=True)


def verify_controls_gee(cands, poll_s: int = 30):
    """Share of each square that is a stable field in GEE (pre-field 2013-2017 and DW field
    every year 2018..END_YEAR). Runs as ONE batch export (interactive calls can hang);
    results cached in control_verified.csv, only squares not yet verified are sent."""
    f = CTRL_DIR / "control_verified.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["ctrl_id", "stable_share"])
    done = done[done["stable_share"].notna()]          # empty results are re-fetched
    todo = cands[~cands["ctrl_id"].isin(done["ctrl_id"])]
    log(f"[controls] {len(cands)} squares to check: {len(cands) - len(todo)} already verified "
        f"(cache), {len(todo)} to send to GEE")
    if len(todo):
        key = hashlib.md5("|".join(sorted(todo["ctrl_id"])).encode()).hexdigest()[:10]
        aid = f"{C.ASSET_FOLDER}/ctrl_verify_{key}"
        active = None if _asset_exists(aid) else find_active_task(f"f2c_ctrl_verify_{key}")
        if _asset_exists(aid):
            log(f"[controls] result already in GEE ({aid}) - downloading")
        elif active is not None:
            log(f"[controls] same check is already running in GEE ({active.id}) - re-attaching")
            wait_tasks([active], poll_s=poll_s)
        else:
            log("[controls] building GEE computation (CORINE + Landsat NDVI + Dynamic World)")
            stable = D.transition_images()[3].unmask(0).rename("stable_share")
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"ctrl_id": cid})
                                       for cid, g in zip(todo["ctrl_id"], todo.geometry)])
            res = stable.reduceRegions(fc, ee.Reducer.mean(), scale=C.DETECT_SCALE,
                                       crs=C.DETECT_CRS, tileScale=4)
            task = ee.batch.Export.table.toAsset(
                collection=res.map(lambda x: x.setGeometry(x.geometry().centroid(1))),  # assets need a geometry
                description=f"f2c_ctrl_verify_{key}", assetId=aid)
            task.start()
            log(f"[controls] Started GEE check of {len(todo)} control squares -> {aid}")
            log("[controls] typical time 10-60 min (GEE queue); heartbeat every 2 min below")
            wait_tasks([task], poll_s=poll_s)
        if not _asset_exists(aid):
            raise RuntimeError(f"GEE check failed - no result asset {aid}. See the FAILED "
                               "message above / in the Tasks tab, then re-run the cell.")
        # single-band image + mean reducer -> GEE names the property "mean"
        rows = [{"ctrl_id": x["properties"]["ctrl_id"],
                 "stable_share": x["properties"].get("stable_share",
                                                     x["properties"].get("mean", np.nan))}
                for x in ee.FeatureCollection(aid).getInfo()["features"]]
        n_ok = sum(r["stable_share"] is not None and r["stable_share"] == r["stable_share"]
                   for r in rows)
        log(f"[controls] {n_ok}/{len(rows)} results have a value")
        log(f"[controls] downloaded {len(rows)} results")
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        CTRL_DIR.mkdir(parents=True, exist_ok=True)
        done.to_csv(f, index=False)
    return cands.merge(done, on="ctrl_id", how="left")


def select_controls_all(treated_fn, cands_all, ratio=CONTROL_RATIO, oversample=3,
                        min_stable=0.9):
    """For each dataset: n_ctrl = ceil(ratio * n_treated); oversample nearest candidates,
    verify in GEE, then pick the final controls among verified squares."""
    log(f"[controls] step 1/3: preselecting nearest candidates (x{oversample}) "
        f"from {len(cands_all):,} OSM squares")
    pre = []
    for fkey in DATASETS:
        t = treated_fn[treated_fn["function"] == fkey]
        n = math.ceil(ratio * len(t))
        got = pick_controls(t, cands_all, n * oversample)
        log(f"           {DATASETS[fkey]}: {len(t)} treated -> need {n} controls, "
            f"preselected {len(got)}")
        pre.append(got)
    pool = pd.concat(pre).drop_duplicates("ctrl_id")
    log(f"[controls] step 2/3: GEE check that {len(pool)} unique squares were fields 2013-2026")
    if pool.empty:
        return {}
    pool = gpd.GeoDataFrame(pool.drop(columns=["matched_to", "match_dist_km"]),
                            geometry="geometry", crs=4326)
    ver = verify_controls_gee(pool)
    ok = ver[ver["stable_share"] >= min_stable]
    log(f"[controls] GEE check: {len(ok)}/{len(ver)} candidate squares were fields "
        f"in the whole period (stable share >= {min_stable:.0%})")
    log(f"[controls] step 3/3: final selection among {len(ok)} verified squares")
    out = {}
    for fkey in DATASETS:
        t = treated_fn[treated_fn["function"] == fkey]
        n = math.ceil(ratio * len(t))
        out[fkey] = pick_controls(t, ok, n)
        flag = "" if len(out[fkey]) >= n else "  <-- fewer than target"
        log(f"           {DATASETS[fkey]}: {len(out[fkey])}/{n} controls{flag}")
    return out


# ======================================================================================
# 4. Annual GEE panel (site level)
# ======================================================================================
def annual_image(years=PANEL_YEARS, region=None) -> ee.Image:
    """region: geometry of the sites - scenes outside it are skipped (big speed-up)."""
    jja = ee.Filter.calendarRange(6, 8, "month")
    bands = []
    for y in years:
        s, e = f"{y}-01-01", f"{y + 1}-01-01"
        ls = landsat_col(s, e, region=region)
        lst = ls.select("lst")
        era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(s, e)
        wind = era.map(lambda i: i.select("u_component_of_wind_10m")
                       .hypot(i.select("v_component_of_wind_10m")).rename("w")).mean()
        bands += [
            lst.mean().rename(f"lst_day_mean_{y}"),
            lst.filter(jja).mean().rename(f"lst_day_jja_{y}"),
            lst.count().rename(f"lst_n_obs_{y}"),
            ls.select("ndvi").filter(jja).median().rename(f"ndvi_jja_{y}"),
            era.select("total_precipitation_sum").sum().multiply(1000).rename(f"precip_mm_{y}"),
            era.filter(jja).select("total_precipitation_sum").sum().multiply(1000)
               .rename(f"precip_jja_mm_{y}"),
            era.select("temperature_2m").mean().subtract(273.15).rename(f"t2m_c_{y}"),
            era.filter(jja).select("temperature_2m").mean().subtract(273.15)
               .rename(f"t2m_jja_c_{y}"),
            wind.rename(f"wind_ms_{y}"),
            era.select("volumetric_soil_water_layer_1").mean().rename(f"soil_moist_{y}"),
            era.select("surface_solar_radiation_downwards_sum").sum().divide(1e6)
               .rename(f"solar_mj_m2_{y}"),
        ]
        if y >= 2016:
            bands.append(dw_year(y, region).select("built").rename(f"dw_built_{y}"))
    e = dem()
    bands += [e.rename("elev"), ee.Terrain.slope(e).rename("slope"),
              ee.Terrain.aspect(e).rename("aspect"),
              e.subtract(e.focalMean(500, "circle", "meters")).rename("tpi_500m")]
    return ee.Image.cat(bands)


def extract_panel(sites, id_col="site_id", years=PANEL_YEARS):
    """One Export.table.toAsset for all sites; result cached as parquet (wide)."""
    key = hashlib.md5(("|".join(sorted(sites[id_col])) + str(years)).encode()).hexdigest()[:10]
    f = PANEL_RAW / f"panel_wide_{key}.parquet"
    if f.exists():
        log(f"[panel] cached: {f.name}")
        return pd.read_parquet(f)
    log(f"[panel] {len(sites)} sites x {len(years)} years")
    aid = f"{C.ASSET_FOLDER}/panel_{key}"
    active = None if _asset_exists(aid) else find_active_task(f"f2c_panel_{key}")
    if active is not None:
        log(f"[panel] same export is already running in GEE ({active.id}) - re-attaching")
        wait_tasks([active], poll_s=60)
    elif not _asset_exists(aid):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {id_col: sid})
                                   for sid, g in zip(sites[id_col], sites.geometry)])
        res = annual_image(years, region=fc.geometry()).reduceRegions(fc, ee.Reducer.mean(), scale=30,
                                                crs=C.DETECT_CRS, tileScale=8)
        task = ee.batch.Export.table.toAsset(collection=res.map(lambda x: x.setGeometry(x.geometry().centroid(1))),  # assets need a geometry
                                             description=f"f2c_panel_{key}", assetId=aid)
        log("[panel] building GEE computation (Landsat LST, ERA5-Land, DEM, Dynamic World)")
        task.start()
        log(f"[panel] Started panel export for {len(sites)} sites -> {aid}")
        log("[panel] typical time 15-90 min; heartbeat every 2 min below")
        wait_tasks([task], poll_s=60)
    else:
        log(f"[panel] result already in GEE ({aid}) - downloading")
    if not _asset_exists(aid):
        raise RuntimeError(f"Panel export failed - no result asset {aid}. See the FAILED "
                           "message above / in the Tasks tab, then re-run the cell.")
    rows = [x["properties"] for x in ee.FeatureCollection(aid).getInfo()["features"]]
    wide = pd.DataFrame(rows)
    log(f"[panel] downloaded {len(wide)} sites x {wide.shape[1]} columns")
    PANEL_RAW.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(f)
    return wide


def wide_to_long(wide, id_col="site_id", years=PANEL_YEARS):
    pat = re.compile(r"^(.+)_(\d{4})$")
    yearly = [c for c in wide.columns if pat.match(c)]
    static = [c for c in wide.columns if c not in yearly]
    long = wide.melt(id_vars=[id_col], value_vars=yearly, var_name="var", value_name="value")
    long[["var", "year"]] = long["var"].str.extract(pat)
    long["year"] = long["year"].astype(int)
    long = long.pivot_table(index=[id_col, "year"], columns="var", values="value",
                            aggfunc="first").reset_index()
    full = pd.MultiIndex.from_product([wide[id_col].unique(), years],
                                      names=[id_col, "year"]).to_frame(index=False)
    long = full.merge(long, on=[id_col, "year"], how="left")
    return long.merge(wide[static], on=id_col, how="left")


# ======================================================================================
# 5. Datasets with treatment-state dummies
# ======================================================================================
def add_states(df):
    """pre / construction / post for treated (construction only if onset < completion);
    controls get state 'control' and zeros."""
    d = df.copy()
    tr = d["treated"] == 1
    on, co, y = d["onset"], d["completion"], d["year"]
    d["has_construction_phase"] = (tr & (on < co)).astype(int)
    d["d_pre"] = (tr & (y < on)).astype(int)
    d["d_construction"] = (tr & (y >= on) & (y < co)).astype(int)
    d["d_post"] = (tr & (y >= co)).astype(int)
    d["state"] = np.select([~tr, d["d_pre"] == 1, d["d_construction"] == 1, d["d_post"] == 1],
                           ["control", "pre", "construction", "post"], default="pre")
    d["rel_year"] = np.where(tr, y - co, np.nan)      # years since completion
    d["first_treat"] = np.where(tr, on, 0)            # cohort for staggered DiD (CS: 0 = never)
    return d


def build_datasets(treated_fn, controls_by_fn, panel_long, out_dir=C.PREPROCESSED):
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for fkey, name in DATASETS.items():
        t = treated_fn[treated_fn["function"] == fkey]
        c = controls_by_fn.get(fkey, pd.DataFrame())
        if t.empty:
            print(f"{name}: no treated sites - skipped")
            continue
        meta = pd.concat([
            pd.DataFrame({"site_id": t["cand_id"], "treated": 1, "function": fkey,
                          "city": t["city"], "area_ha": t["area_ha"],
                          "onset": t["onset"].astype(float),
                          "completion": t["completion"].astype(float),
                          "function_share": t["function_share"], "matched_to": None}),
            pd.DataFrame({"site_id": c.get("ctrl_id", pd.Series(dtype=str)), "treated": 0,
                          "function": "control_field", "city": c.get("city"),
                          "area_ha": c.get("area_ha"), "onset": np.nan, "completion": np.nan,
                          "function_share": np.nan, "matched_to": c.get("matched_to")}),
        ], ignore_index=True)
        df = meta.merge(panel_long, on="site_id", how="left")
        df = add_states(df).sort_values(["treated", "site_id", "year"],
                                        ascending=[False, True, True])
        df.insert(0, "dataset", name)
        df.to_parquet(out_dir / f"panel_{name}.parquet", index=False)
        df.to_csv(out_dir / f"panel_{name}.csv", index=False)
        res[name] = df
        print(f"{name}: {meta.treated.sum()} treated + {(meta.treated == 0).sum()} controls, "
              f"{len(df)} site-years -> panel_{name}.parquet")
    return res
