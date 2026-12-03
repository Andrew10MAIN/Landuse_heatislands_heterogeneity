"""Shared Earth Engine helpers: init, Dynamic World annual composites, Landsat L2 prep."""
import time

import ee

from . import config as C

DW_BANDS = ["water", "trees", "grass", "flooded_vegetation", "crops",
            "shrub_and_scrub", "built", "bare", "snow_and_ice"]


def init(project: str | None = None) -> None:
    """Initialise EE; triggers browser authentication the first time."""
    project = project or C.GEE_PROJECT
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)
    print(f"Earth Engine initialised (project={project})")


def ensure_asset_folder(folder: str = C.ASSET_FOLDER) -> None:
    try:
        ee.data.getAsset(folder)
    except Exception:
        ee.data.createAsset({"type": "FOLDER"}, folder)
        print("Created asset folder", folder)


# --------------------------------------------------------------------------------------
# Dynamic World
# --------------------------------------------------------------------------------------
def dw_year(year: int, region=None) -> ee.Image:
    """Season (Apr-Oct) mean class probabilities + argmax label for one year.
    region: optional geometry to pre-filter scenes (much faster for small areas)."""
    m0, m1 = C.SEASON_MONTHS
    col = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filter(ee.Filter.calendarRange(m0, m1, "month"))
           .select(DW_BANDS))
    if region is not None:
        col = col.filterBounds(region)
    mean = col.mean()
    label = mean.toArray().arrayArgmax().arrayGet([0]).rename("label")
    return mean.addBands(label).set("year", year)


# --------------------------------------------------------------------------------------
# Landsat 8/9 Collection 2 Level-2
# --------------------------------------------------------------------------------------
def prep_landsat(img: ee.Image) -> ee.Image:
    """Cloud/shadow/snow mask (QA_PIXEL bits 0-5), NDVI, NDBI and LST in deg C."""
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
    sr = img.select(["SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
    ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("ndvi")
    ndbi = sr.normalizedDifference(["SR_B6", "SR_B5"]).rename("ndbi")
    st = img.select("ST_B10")
    lst = st.multiply(0.00341802).add(149.0).subtract(273.15).rename("lst")
    lst_ok = st.gt(0).And(img.select("ST_QA").multiply(0.01).lt(5))   # uncertainty < 5 K
    out = (ndvi.addBands(ndbi).updateMask(clear)
           .addBands(lst.updateMask(clear.And(lst_ok))))
    return ee.Image(out.copyProperties(img, ["system:time_start", "SPACECRAFT_ID"]))


def landsat_col(start: str, end: str, max_cloud: float = 80, region=None) -> ee.ImageCollection:
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
           .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterDate(start, end)
           .filter(ee.Filter.lt("CLOUD_COVER", max_cloud)))
    if region is not None:
        col = col.filterBounds(region)
    return col.map(prep_landsat)


# --------------------------------------------------------------------------------------
# Static layers
# --------------------------------------------------------------------------------------
def dem() -> ee.Image:
    """Copernicus GLO-30 DEM mosaic with a fixed projection (needed for terrain ops)."""
    # GLO30_2024_1 supersedes COPERNICUS/DEM/GLO30; first band = elevation
    return (ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").mosaic().select([0])
            .setDefaultProjection("EPSG:4326", None, 30).rename("elev"))


def clc2012() -> ee.Image:
    return ee.Image("COPERNICUS/CORINE/V20/100m/2012").select("landcover")


# --------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------
def wait_tasks(tasks, poll_s: int = 30, heartbeat_min: float = 2) -> None:
    """Block until all tasks finish. Prints every status change and, while waiting,
    a heartbeat line every `heartbeat_min` minutes with elapsed time."""
    t0 = time.time()
    last, last_beat = {}, t0
    ids = ", ".join(getattr(t, "id", "?") or "?" for t in tasks)
    print(f"{time.strftime('%H:%M:%S')}  waiting for {len(tasks)} GEE task(s) [{ids}] "
          f"- progress also in code.earthengine.google.com -> Tasks", flush=True)
    while True:
        states = {}
        for t in tasks:
            st = t.status()
            states[st["description"]] = st["state"]
            if last.get(st["description"]) != st["state"]:
                msg = st.get("error_message", "")
                print(f"{time.strftime('%H:%M:%S')}  {st['description']}: {st['state']} {msg}",
                      flush=True)
        last = states
        if all(s in ("COMPLETED", "FAILED", "CANCELLED") for s in states.values()):
            print(f"{time.strftime('%H:%M:%S')}  done after {(time.time() - t0) / 60:.1f} min",
                  flush=True)
            break
        if time.time() - last_beat >= heartbeat_min * 60:
            summary = ", ".join(f"{k}={v}" for k, v in states.items())
            print(f"{time.strftime('%H:%M:%S')}  ... still waiting "
                  f"({(time.time() - t0) / 60:.0f} min): {summary}", flush=True)
            last_beat = time.time()
        time.sleep(poll_s)


def find_active_task(description: str):
    """Returns a READY/RUNNING task with this description (started earlier, e.g. before the
    notebook was interrupted), or None. Lets cells re-attach instead of starting a duplicate."""
    try:
        for t in ee.batch.Task.list():
            st = t.status()
            if st.get("description") == description and st.get("state") in ("READY", "RUNNING"):
                return t
    except Exception as e:
        print("Could not list GEE tasks:", e)
    return None


def fc_to_gdf(fc: ee.FeatureCollection):
    """Download a (small) FeatureCollection to a GeoDataFrame (EPSG:4326)."""
    import geopandas as gpd
    try:
        return ee.data.computeFeatures({"expression": fc,
                                        "fileFormat": "GEOPANDAS_GEODATAFRAME"}).set_crs(4326)
    except Exception:
        info = fc.getInfo()
        return gpd.GeoDataFrame.from_features(info["features"], crs=4326)
