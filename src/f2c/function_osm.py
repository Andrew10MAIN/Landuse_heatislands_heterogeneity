"""Building function of a site from OpenStreetMap (Overpass API)."""
import json
import time
from pathlib import Path

import requests
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import linemerge, polygonize, unary_union

from . import config as C

CATEGORIES = ["residential_multi", "residential_single", "industrial", "warehouse_logistics",
              "office", "commercial", "public", "agricultural", "other", "unknown"]

OSM_BUILDING_MAP = {
    "apartments": "residential_multi", "residential": "residential_multi",
    "dormitory": "residential_multi",
    "house": "residential_single", "detached": "residential_single",
    "semidetached_house": "residential_single", "terrace": "residential_single",
    "bungalow": "residential_single",
    "industrial": "industrial", "manufacture": "industrial",
    "warehouse": "warehouse_logistics", "storage_tank": "warehouse_logistics",
    "silo": "warehouse_logistics", "hangar": "warehouse_logistics",
    "office": "office",
    "retail": "commercial", "commercial": "commercial", "supermarket": "commercial",
    "kiosk": "commercial", "hotel": "commercial",
    "school": "public", "kindergarten": "public", "hospital": "public",
    "university": "public", "college": "public", "public": "public", "civic": "public",
    "government": "public", "church": "public", "sports_hall": "public",
    "farm": "agricultural", "farm_auxiliary": "agricultural", "barn": "agricultural",
    "greenhouse": "agricultural", "cowshed": "agricultural",
    "garage": "other", "garages": "other", "roof": "other", "service": "other",
    "carport": "other", "shed": "other", "parking": "other",
}
LANDUSE_MAP = {"residential": "residential_multi", "industrial": "industrial",
               "commercial": "commercial", "retail": "commercial",
               "farmyard": "agricultural", "education": "public"}


def classify_osm_tags(tags: dict, landuse: str | None = None) -> str:
    b = tags.get("building", "yes")
    if b in OSM_BUILDING_MAP:
        return OSM_BUILDING_MAP[b]
    if "office" in tags:
        return "office"
    if "shop" in tags:
        return "commercial"
    if tags.get("amenity") in ("school", "kindergarten", "hospital", "university", "clinic"):
        return "public"
    if b == "construction":
        return "unknown"
    if landuse in LANDUSE_MAP:
        return LANDUSE_MAP[landuse]
    return "unknown"


# --------------------------------------------------------------------------------------
# Overpass
# --------------------------------------------------------------------------------------
def overpass(query: str, retries: int = 2) -> dict:
    last = None
    for attempt in range(retries):
        for url in C.OVERPASS_URLS:
            try:
                r = requests.post(url, data={"data": query}, timeout=90)
                if r.status_code == 200:
                    time.sleep(C.OVERPASS_SLEEP_S)
                    return r.json()
                last = f"{url} HTTP {r.status_code}: {r.text[:200]}"
                print("[Overpass]", last)
            except Exception as e:     # network hiccup -> next mirror
                last = f"{url} {e}"
                print("[Overpass]", last)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass failed: {last}")


def site_query(bounds) -> str:
    w, s, e, n = bounds
    bb = f"{s},{w},{n},{e}"
    return f"""[out:json][timeout:120];
(way["building"]({bb}); relation["building"]({bb}););
out tags geom;
(way["landuse"]({bb}); relation["landuse"]({bb});
 way["power"="plant"]({bb}); way["power"="generator"]["generator:source"="solar"]({bb});
 relation["power"="plant"]({bb}););
out tags geom;"""


def element_geometry(el: dict):
    """Overpass element (out geom) -> shapely Polygon/MultiPolygon or None."""
    try:
        if el["type"] == "way":
            pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
            if len(pts) >= 4 and pts[0] == pts[-1]:
                poly = Polygon(pts)
                return poly if poly.is_valid else poly.buffer(0)
            return None
        if el["type"] == "relation":
            outers, inners = [], []
            for m in el.get("members", []):
                if m.get("type") != "way" or "geometry" not in m:
                    continue
                line = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                (inners if m.get("role") == "inner" else outers).append(line)
            if not outers:
                return None
            outer = unary_union(list(polygonize(linemerge(outers))))
            if inners:
                outer = outer.difference(unary_union(list(polygonize(linemerge(inners)))))
            return outer if not outer.is_empty else None
    except Exception:
        return None
    return None


def fetch_site_osm(site_id: str, geom_4326, cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{site_id}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    data = overpass(site_query(geom_4326.buffer(0.001).bounds))
    f.write_text(json.dumps(data), encoding="utf-8")
    return data


def summarise_site_osm(site_geom_4326, data: dict) -> dict:
    """Footprint area (m2) per category inside the site + solar/landuse shares."""
    import geopandas as gpd

    buildings, landuse, solar = [], [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        g = element_geometry(el)
        if g is None:
            continue
        if "building" in tags:
            buildings.append((tags, g))
        elif tags.get("power") in ("plant", "generator") and (
                "solar" in tags.get("plant:source", "") or
                "solar" in tags.get("generator:source", "")):
            solar.append(g)
        elif "landuse" in tags:
            landuse.append((tags["landuse"], g))

    to_m = lambda geoms: gpd.GeoSeries(geoms, crs=4326).to_crs(2180)
    site_m = to_m([site_geom_4326]).iloc[0]
    out = {f"osm_{c}_m2": 0.0 for c in CATEGORIES}
    out.update(osm_n_buildings=0, osm_solar_share=0.0)

    lu_m = to_m([g for _, g in landuse]) if landuse else None
    if buildings:
        b_m = to_m([g for _, g in buildings])
        for (tags, _), bg in zip(buildings, b_m):
            inter = bg.intersection(site_m).area
            if inter <= 0:
                continue
            lu = None
            if lu_m is not None:
                c = bg.representative_point()
                for (lu_name, _), lg in zip(landuse, lu_m):
                    if lg.contains(c):
                        lu = lu_name
                        break
            out[f"osm_{classify_osm_tags(tags, lu)}_m2"] += inter
            out["osm_n_buildings"] += 1
    if solar:
        out["osm_solar_share"] = unary_union(list(to_m(solar))).intersection(site_m).area \
            / site_m.area
    if landuse:
        best = max(((n, lg.intersection(site_m).area) for (n, _), lg in zip(landuse, lu_m)),
                   key=lambda t: t[1])
        out["osm_main_landuse"] = best[0] if best[1] > 0.2 * site_m.area else None
    return out


def admin_teryt(lat: float, lon: float, cache: dict) -> str | None:
    """4-digit powiat TERYT via Overpass is_in (OSM tag teryt:terc on admin_level=6)."""
    key = f"{lat:.4f},{lon:.4f}"
    if key in cache:
        return cache[key]
    q = f"""[out:json][timeout:60];
is_in({lat},{lon})->.a;
area.a["boundary"="administrative"]["admin_level"="6"];
out tags;"""
    data = overpass(q)
    terc = None
    for el in data.get("elements", []):
        t = el.get("tags", {}).get("teryt:terc")
        if t:
            terc = t[:4]
            break
    cache[key] = terc
    return terc


# --------------------------------------------------------------------------------------
# Offline alternative: local Geofabrik PBF (no Overpass). Uses quackosm (DuckDB).
# --------------------------------------------------------------------------------------
PBF_TAGS = {"building": True, "landuse": True, "power": ["plant", "generator"],
            "plant:source": True, "generator:source": True, "shop": True, "office": True,
            "amenity": ["school", "kindergarten", "hospital", "university", "clinic"],
            "admin_level": ["6"], "teryt:terc": True}   # powiat polygons -> TERYT for BDOT


def load_osm_from_pbf(sites, pbf_path=None, buffer_m: float = 50, cache=None, area=None,
                      tags=None):
    """Reads buildings / landuse / solar from the PBF only inside the site polygons
    (+buffer). Result cached as parquet in RAW_FUNCTION (key = number of sites)."""
    import geopandas as gpd
    import quackosm as qosm
    pbf_path = pbf_path or C.OSM_PBF
    import hashlib
    if cache is None:
        key = hashlib.md5("|".join(sorted(map(str, sites.iloc[:, 0]))).encode()).hexdigest()[:8]
        cache = C.RAW_FUNCTION / f"osm_pbf_{len(sites)}sites_{key}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    if area is None:
        area = sites.to_crs(2180).buffer(buffer_m).to_crs(4326).union_all()
    tags = tags or PBF_TAGS
    g = qosm.convert_pbf_to_geodataframe(
        str(pbf_path), tags_filter=tags, geometry_filter=area,
        working_directory=str(C.RAW_FUNCTION / "quackosm"), verbosity_mode="transient")
    g = g.reset_index()
    g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    for c in tags:
        if c not in g.columns:
            g[c] = None
    C.RAW_FUNCTION.mkdir(parents=True, exist_ok=True)
    g.to_parquet(cache)
    return g


def summarise_sites_osm_gdf(sites, osm, id_col: str = "cand_id"):
    """Same output columns as summarise_site_osm, for all sites at once."""
    import geopandas as gpd
    import numpy as np
    import pandas as pd

    s = sites[[id_col, "geometry"]].to_crs(2180)
    o = osm.to_crs(2180)
    # keep only OSM features near the sites (the city-level extract can be large)
    near = np.unique(o.sindex.query(s.geometry.buffer(100), predicate="intersects")[1])
    o = o.iloc[near]
    is_b = o["building"].notna()
    is_solar = (o["power"].isin(["plant", "generator"])
                & (o["plant:source"].fillna("").str.contains("solar")
                   | o["generator:source"].fillna("").str.contains("solar")))
    lu = o[o["landuse"].notna() & ~is_b][["landuse", "geometry"]]
    b = o[is_b].copy()

    rows = {sid: {f"osm_{c}_m2": 0.0 for c in CATEGORIES} | {"osm_n_buildings": 0,
            "osm_solar_share": 0.0, "osm_main_landuse": None} for sid in s[id_col]}
    if len(b):
        pts = b.copy(); pts["geometry"] = b.representative_point()
        j = gpd.sjoin(pts, lu, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        b["lu"] = j["landuse_right"] if "landuse_right" in j else None
        tag_cols = [c for c in ("building", "shop", "office", "amenity") if c in b]
        b["category"] = [classify_osm_tags({k: v for k, v in zip(tag_cols, vals) if v is not None
                                            and v == v}, lu_)
                         for vals, lu_ in zip(b[tag_cols].itertuples(index=False), b["lu"])]
        inter = gpd.overlay(b[["category", "geometry"]], s, how="intersection",
                            keep_geom_type=True)
        inter["a"] = inter.area
        for (sid, cat), a in inter.groupby([id_col, "category"])["a"].sum().items():
            rows[sid][f"osm_{cat}_m2"] += a
        for sid, n in inter.groupby(id_col).size().items():
            rows[sid]["osm_n_buildings"] = int(n)
    site_area = s.set_index(id_col).area
    sol = o[is_solar]
    if len(sol):
        si = gpd.overlay(sol[["geometry"]].dissolve().reset_index(drop=True), s,
                         how="intersection", keep_geom_type=True)
        for sid, a in zip(si[id_col], si.area):
            rows[sid]["osm_solar_share"] = a / site_area[sid]
    if len(lu):
        li = gpd.overlay(lu, s, how="intersection", keep_geom_type=True)
        li["a"] = li.area
        best = li.sort_values("a", ascending=False).drop_duplicates(id_col)
        for sid, name, a in zip(best[id_col], best["landuse"], best["a"]):
            if a > 0.2 * site_area[sid]:
                rows[sid]["osm_main_landuse"] = name
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(id_col).reset_index()


def teryt_from_osm(sites, osm, id_col: str = "cand_id"):
    """4-digit powiat TERYT per site from admin_level=6 polygons in the PBF extract."""
    import geopandas as gpd
    adm = osm[(osm["admin_level"].astype(str) == "6") & osm["teryt:terc"].notna()]
    pts = sites[[id_col, "geometry"]].copy()
    pts["geometry"] = sites.geometry.representative_point()
    j = gpd.sjoin(pts.to_crs(4326), adm[["teryt:terc", "geometry"]].to_crs(4326),
                  how="left", predicate="within")
    j = j[~j[id_col].duplicated()]
    return j.set_index(id_col)["teryt:terc"].astype(str).str[:4].where(
        j.set_index(id_col)["teryt:terc"].notna())
