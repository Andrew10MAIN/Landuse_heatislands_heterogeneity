"""Detection of field -> built-up transitions (treated) and stable fields (controls) in GEE.

Treated pixel (30 m):
  * field before: CORINE 2012 agricultural  AND  Landsat summer NDVI p90 >= 0.5 in 2013-2015
    AND Dynamic World 2016-2017 label grass/crops, built < 0.15, built+bare < 0.5
  * onset  = first year (>= 2018) from which "development" (built+bare >= 0.5 or built >= 0.35)
             holds in every following year up to END_YEAR
  * completion = first year from which "built" (built >= 0.35 or label built) holds up to END_YEAR
  * completion <= COMPLETION_MAX (2024)
Treated pixels are vectorised into connected sites; sites of 4-150 ha are kept.

Control square (250 x 250 m):
  * the same "field before" conditions AND field (grass/crops, low built/bare) in every
    Dynamic World year 2016..END_YEAR  AND  >= 300 m from any built pixel in END_YEAR.
"""
import re

import ee
import numpy as np
import pandas as pd

from . import config as C
from .gee_common import dw_year, landsat_col, dem, clc2012, ensure_asset_folder, fc_to_gdf


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def city_fc(cities=None) -> ee.FeatureCollection:
    cities = cities or C.CITIES
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]).buffer(r * 1000), {"city": name})
        for name, lat, lon, r in cities])


# --------------------------------------------------------------------------------------
# Pixel masks
# --------------------------------------------------------------------------------------
def pre_field_mask() -> ee.Image:
    lo, hi = C.CLC2012_AGRI
    clc = clc2012()
    agri = clc.gte(lo).And(clc.lte(hi))

    ndvi_ok = ee.Image(1)
    for y in C.PRE_FIELD_YEARS_LANDSAT:
        p90 = (landsat_col(f"{y}-05-01", f"{y}-10-01").select("ndvi")
               .reduce(ee.Reducer.percentile([90])))
        ndvi_ok = ndvi_ok.And(p90.gte(C.PRE_NDVI_P90_MIN))

    dw_ok = ee.Image(1)
    for y in C.PRE_FIELD_YEARS_DW:
        d = dw_year(y)
        is_field = d.select("label").remap(list(C.FIELD_CLASSES_DW),
                                           [1] * len(C.FIELD_CLASSES_DW), 0)
        dw_ok = (dw_ok.And(is_field)
                 .And(d.select("built").lt(C.PRE_BUILT_MAX))
                 .And(d.select("built").add(d.select("bare")).lt(C.DEV_THRESHOLD)))
    return agri.And(ndvi_ok).And(dw_ok).unmask(0).rename("pre_field")


def _flags(built_p: ee.Image, bare_p: ee.Image, label: ee.Image):
    """(is_dev, is_built, is_field) for one year from DW probabilities (0-1) and label."""
    is_built = built_p.gte(C.COMPLETE_BUILT_MIN).Or(label.eq(C.BUILT_CLASS_DW))
    is_dev = built_p.add(bare_p).gte(C.DEV_THRESHOLD).Or(is_built)
    is_field = (label.remap(list(C.FIELD_CLASSES_DW), [1] * len(C.FIELD_CLASSES_DW), 0)
                .And(built_p.lt(C.PRE_BUILT_MAX))
                .And(built_p.add(bare_p).lt(C.DEV_THRESHOLD)))
    return is_dev, is_built, is_field


def _transitions(get_year, pre: ee.Image):
    """Shared logic. get_year(y) -> (built_p, bare_p, label).
    Returns (treated, onset, completion, stable_field, built_end)."""
    years = list(range(C.ONSET_MIN, C.END_YEAR + 1))
    dev, built, field = {}, {}, {}
    for y in years:
        dev[y], built[y], field[y] = _flags(*get_year(y))

    # sustained-until-END flags, computed backwards
    sus_dev, sus_built = {}, {}
    nd, nb = ee.Image(1), ee.Image(1)
    for y in reversed(years):
        sus_dev[y] = dev[y].And(nd); nd = sus_dev[y]
        sus_built[y] = built[y].And(nb); nb = sus_built[y]

    onset, completion = ee.Image(0), ee.Image(0)
    for y in reversed(years):                       # overwrite -> earliest year wins
        onset = onset.where(sus_dev[y], y)
        completion = completion.where(sus_built[y], y)
    onset, completion = onset.rename("onset"), completion.rename("completion")

    treated = (pre.And(onset.gte(C.ONSET_MIN)).And(completion.gt(0))
               .And(completion.lte(C.COMPLETION_MAX))).rename("treated")
    stable = pre
    for y in years:
        stable = stable.And(field[y])
    return treated, onset, completion, stable.rename("stable_field"), built[C.END_YEAR]


def transition_images():
    """Live version (computes Dynamic World composites on the fly). Prefer the base asset."""
    def get_year(y):
        d = dw_year(y)
        return d.select("built"), d.select("bare"), d.select("label")
    return _transitions(get_year, pre_field_mask())


def matching_covariates() -> ee.Image:
    """Covariates for matching controls to treated sites (pre-period)."""
    ndvi_pre = (landsat_col(f"{C.PRE_FIELD_YEARS_LANDSAT[0]}-06-01",
                            f"{C.PRE_FIELD_YEARS_LANDSAT[-1]}-09-01")
                .filter(ee.Filter.calendarRange(6, 8, "month"))
                .select(["ndvi", "lst"]).median().rename(["ndvi_pre", "lst_pre"]))
    return dem().addBands(ndvi_pre)


# --------------------------------------------------------------------------------------
# Base image: computed ONCE for the union of all city buffers, then reused by every
# city task (and by any re-run with different thresholds). Raw values are stored,
# thresholds are applied when reading -> changing config does not require re-export.
# --------------------------------------------------------------------------------------
def base_asset_id() -> str:
    return f"{C.ASSET_FOLDER}/base_30m"


def base_exists() -> bool:
    try:
        ee.data.getAsset(base_asset_id())
        return True
    except Exception:
        return False


def build_base_image() -> ee.Image:
    """Int16 image: built_/bare_ (prob x100) + label_ for each DW year 2016..END_YEAR,
    ndvi_p90_min_pre (x1000, min over 2013-2015 of summer NDVI p90), clc2012,
    elev (m), ndvi_pre_x1000, lst_pre_x100."""
    bands = []
    for y in range(C.PRE_FIELD_YEARS_DW[0], C.END_YEAR + 1):
        d = dw_year(y)
        bands += [d.select("built").multiply(100).round().rename(f"built_{y}"),
                  d.select("bare").multiply(100).round().rename(f"bare_{y}"),
                  d.select("label").rename(f"label_{y}")]
    img = ee.Image.cat(bands)
    p90 = [landsat_col(f"{y}-05-01", f"{y}-10-01").select("ndvi")
           .reduce(ee.Reducer.percentile([90])).rename("p90")
           for y in C.PRE_FIELD_YEARS_LANDSAT]
    ndvi_min = ee.ImageCollection(p90).min()
    cov = matching_covariates()
    img = (img.addBands(ndvi_min.multiply(1000).round().rename("ndvi_p90_min_pre"))
              .addBands(clc2012().rename("clc2012"))
              .addBands(cov.select("elev").round().rename("elev"))
              .addBands(cov.select("ndvi_pre").multiply(1000).round().rename("ndvi_pre_x1000"))
              .addBands(cov.select("lst_pre").multiply(100).round().rename("lst_pre_x100")))
    return img.toInt16()


def start_base_image_task(cities=None, overwrite: bool = False):
    """One Export.image.toAsset over the union of all city buffers (30 m, EPSG:2180)."""
    ensure_asset_folder()
    aid = base_asset_id()
    if base_exists():
        if not overwrite:
            print(f"{aid} already exists - pass overwrite=True to recompute")
            return None
        ee.data.deleteAsset(aid)
    region = city_fc(cities).union(100).geometry()
    task = ee.batch.Export.image.toAsset(
        image=build_base_image(), description="f2c_base_30m", assetId=aid, region=region,
        crs=C.DETECT_CRS, scale=C.DETECT_SCALE, maxPixels=1e13,
        pyramidingPolicy={".default": "sample"})
    task.start()
    print("Started base image export ->", aid)
    return task


def transition_images_from_base():
    base = ee.Image(base_asset_id())

    def get_year(y):
        return (base.select(f"built_{y}").divide(100), base.select(f"bare_{y}").divide(100),
                base.select(f"label_{y}"))

    lo, hi = C.CLC2012_AGRI
    clc = base.select("clc2012")
    pre = (clc.gte(lo).And(clc.lte(hi))
           .And(base.select("ndvi_p90_min_pre").divide(1000).gte(C.PRE_NDVI_P90_MIN)))
    for y in C.PRE_FIELD_YEARS_DW:
        pre = pre.And(_flags(*get_year(y))[2])
    pre = pre.unmask(0).rename("pre_field")
    cov = (base.select("elev").toFloat()
           .addBands(base.select("ndvi_pre_x1000").divide(1000).rename("ndvi_pre"))
           .addBands(base.select("lst_pre_x100").divide(100).rename("lst_pre")))
    return (*_transitions(get_year, pre), cov)


# --------------------------------------------------------------------------------------
# Export tasks (one per city, so a failure does not kill everything)
# --------------------------------------------------------------------------------------
def _delete_if_exists(asset_id: str) -> None:
    try:
        ee.data.getAsset(asset_id)
        ee.data.deleteAsset(asset_id)
    except Exception:
        pass


def start_detection_tasks(cities=None, overwrite: bool = True, controls: bool = True,
                          use_base: bool | None = None):
    """Starts Export.table.toAsset tasks: treated polygons and control squares per city.
    use_base=None -> use the precomputed base asset if it exists (fast, cheap)."""
    ensure_asset_folder()
    cities = cities or C.CITIES
    if use_base is None:
        use_base = base_exists()
    if use_base:
        treated, onset, completion, stable, built_end, cov = transition_images_from_base()
        print("Using precomputed base asset", base_asset_id())
    else:
        treated, onset, completion, stable, built_end = transition_images()
        cov = matching_covariates()
        print("Base asset not used - Dynamic World computed on the fly (slow)")
    proj = ee.Projection(C.DETECT_CRS).atScale(C.DETECT_SCALE)

    # stable field far from any built pixel, eroded so a whole square fits
    built_px = built_end.unmask(0).reproject(proj)
    dist_built = built_px.fastDistanceTransform(64).sqrt().multiply(C.DETECT_SCALE)
    core = (stable.And(dist_built.gt(C.CONTROL_MIN_DIST_BUILT_M)).reproject(proj)
            .focalMin(radius=C.CONTROL_SQUARE_M / 2, kernelType="square", units="meters")
            .rename("core").toInt())

    tasks = []
    for name, lat, lon, r in cities:
        roi = ee.Geometry.Point([lon, lat]).buffer(r * 1000)
        s = slug(name)

        # ---- treated polygons
        vec = (treated.selfMask().toInt()
               .reduceToVectors(geometry=roi, crs=C.DETECT_CRS, scale=C.DETECT_SCALE,
                                geometryType="polygon", eightConnected=True,
                                reducer=ee.Reducer.countEvery(), maxPixels=1e10,
                                tileScale=4))
        vec = vec.map(lambda f: f.set("area_ha", f.geometry().area(1).divide(1e4)))
        vec = vec.filter(ee.Filter.rangeContains("area_ha", C.MIN_AREA_HA, C.MAX_AREA_HA))
        stack = onset.addBands(completion).updateMask(treated)
        vec = stack.reduceRegions(vec, ee.Reducer.mode(), scale=C.DETECT_SCALE,
                                  crs=C.DETECT_CRS, tileScale=4)
        vec = cov.reduceRegions(vec, ee.Reducer.mean(), scale=C.DETECT_SCALE,
                                crs=C.DETECT_CRS, tileScale=4)
        vec = vec.map(lambda f: f.set("city", name))
        aid = f"{C.ASSET_FOLDER}/treated_{s}"
        if overwrite:
            _delete_if_exists(aid)
        t = ee.batch.Export.table.toAsset(collection=vec, description=f"f2c_treated_{s}",
                                          assetId=aid)
        t.start(); tasks.append(t)

        # ---- control squares
        if controls:
            pts = core.stratifiedSample(numPoints=C.CONTROL_POINTS_PER_CITY, classBand="core",
                                        classValues=[0, 1],
                                        classPoints=[0, C.CONTROL_POINTS_PER_CITY],
                                        region=roi, scale=C.DETECT_SCALE,
                                        projection=C.DETECT_CRS, geometries=True,
                                        seed=C.RANDOM_SEED, tileScale=4)
            half = C.CONTROL_SQUARE_M / 2
            sq = pts.map(lambda f: ee.Feature(
                f.geometry().buffer(half, 1, C.DETECT_CRS).bounds(1, C.DETECT_CRS),
                {"city": name}))
            sq = sq.map(lambda f: f.set("area_ha", f.geometry().area(1).divide(1e4)))
            sq = cov.reduceRegions(sq, ee.Reducer.mean(), scale=C.DETECT_SCALE,
                                   crs=C.DETECT_CRS, tileScale=4)
            aid = f"{C.ASSET_FOLDER}/control_{s}"
            if overwrite:
                _delete_if_exists(aid)
            t = ee.batch.Export.table.toAsset(collection=sq, description=f"f2c_control_{s}",
                                              assetId=aid)
            t.start(); tasks.append(t)
    print(f"Started {len(tasks)} tasks for {len(cities)} cities")
    return tasks


# --------------------------------------------------------------------------------------
# Fetch + clean (local)
# --------------------------------------------------------------------------------------
def fetch_assets(kind: str):
    """kind: 'treated' or 'control'. Reads all per-city assets into one GeoDataFrame."""
    import geopandas as gpd
    assets = ee.data.listAssets({"parent": C.ASSET_FOLDER}).get("assets", [])
    ids = [a["id"] if "id" in a else a["name"] for a in assets]
    ids = [i for i in ids if i.split("/")[-1].startswith(kind + "_")]
    parts = []
    for aid in ids:
        g = fc_to_gdf(ee.FeatureCollection(aid))
        if len(g):
            parts.append(g)
    if not parts:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=4326)
    gdf = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(gdf, geometry="geometry", crs=4326)


def dedupe_sites(gdf, min_overlap: float = 0.5):
    """Remove duplicates produced by overlapping city buffers (keeps first occurrence)."""
    if gdf.empty:
        return gdf
    g = gdf.to_crs(2180).reset_index(drop=True)
    keep = np.ones(len(g), dtype=bool)
    sidx = g.sindex
    for i in range(len(g)):
        if not keep[i]:
            continue
        for j in sidx.query(g.geometry.iloc[i], predicate="intersects"):
            if j <= i or not keep[j]:
                continue
            inter = g.geometry.iloc[i].intersection(g.geometry.iloc[j]).area
            if inter / min(g.geometry.iloc[i].area, g.geometry.iloc[j].area) >= min_overlap:
                keep[j] = False
    return gdf.reset_index(drop=True).loc[keep].reset_index(drop=True)


def clean_treated(gdf):
    g = dedupe_sites(gdf)
    for col in ("onset", "completion"):
        if col in g:
            g[col] = pd.to_numeric(g[col], errors="coerce").round().astype("Int64")
    g = g[(g["onset"] >= C.ONSET_MIN) & (g["completion"] <= C.COMPLETION_MAX)]
    g = g.reset_index(drop=True)
    g.insert(0, "cand_id", [f"T{i:04d}" for i in range(len(g))])
    keep = ["cand_id", "city", "area_ha", "onset", "completion", "elev", "ndvi_pre",
            "lst_pre", "geometry"]
    return g[[c for c in keep if c in g.columns]]


def clean_controls(gdf):
    g = dedupe_sites(gdf, min_overlap=0.01).reset_index(drop=True)
    g.insert(0, "cand_id", [f"C{i:04d}" for i in range(len(g))])
    keep = ["cand_id", "city", "area_ha", "elev", "ndvi_pre", "lst_pre", "geometry"]
    return g[[c for c in keep if c in g.columns]]


def summary_tables(treated, controls=None) -> dict:
    out = {
        "per_city": treated.groupby("city").agg(n=("cand_id", "size"),
                                                area_ha=("area_ha", "sum"))
                           .sort_values("n", ascending=False),
        "onset_x_completion": pd.crosstab(treated["onset"], treated["completion"],
                                          margins=True),
        "area_bins": pd.cut(treated["area_ha"], [4, 6, 10, 20, 50, 150])
                       .value_counts().sort_index(),
    }
    if controls is not None:
        out["controls_per_city"] = controls.groupby("city").size().rename("n_controls")
    return out
