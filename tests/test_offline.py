"""Offline tests of the non-GEE logic (no network). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f2c import config as C, detect, classify  # noqa: E402
from f2c.function_osm import summarise_site_osm, classify_osm_tags  # noqa: E402
from f2c.function_bdot import classify_bdot, summarise_sites_bdot  # noqa: E402

LON, LAT = 19.40, 51.70
SITE = box(LON, LAT, LON + 0.004, LAT + 0.003)       # ~28 x 33 m * 10 -> ~9 ha


def way(coords, tags):
    return {"type": "way", "tags": tags,
            "geometry": [{"lon": x, "lat": y} for x, y in coords]}


def sq(x0, y0, d):
    return [(x0, y0), (x0 + d, y0), (x0 + d, y0 + d), (x0, y0 + d), (x0, y0)]


def test_osm_summary():
    data = {"elements": [
        way(sq(LON + 0.0005, LAT + 0.0005, 0.0004), {"building": "apartments"}),
        way(sq(LON + 0.0015, LAT + 0.0005, 0.0004), {"building": "yes"}),
        way(sq(LON + 0.0025, LAT + 0.0005, 0.0002), {"building": "garage"}),
        way(sq(LON, LAT, 0.004), {"landuse": "residential"}),
        way(sq(LON + 0.1, LAT, 0.001), {"building": "warehouse"}),   # outside site
    ]}
    s = summarise_site_osm(SITE, data)
    assert s["osm_n_buildings"] == 3
    assert s["osm_residential_multi_m2"] > 2 * s["osm_other_m2"] > 0
    assert s["osm_warehouse_logistics_m2"] == 0
    assert s["osm_main_landuse"] == "residential"
    assert classify_osm_tags({"building": "yes", "shop": "x"}) == "commercial"


def test_bdot_classify_and_overlay():
    assert classify_bdot("budynki o trzech i więcej mieszkaniach") == "residential_multi"
    assert classify_bdot("budynki mieszkalne jednorodzinne") == "residential_single"
    assert classify_bdot("zbiorniki, silosy i budynki magazynowe") == "warehouse_logistics"
    assert classify_bdot("pozostałe budynki niemieszkalne") == "other"
    assert classify_bdot("", "BUBD11") == "industrial"
    sites = gpd.GeoDataFrame({"site_id": ["A"]}, geometry=[SITE], crs=4326).to_crs(2180)
    bud = gpd.GeoDataFrame({"category": ["industrial", "office"]},
                           geometry=[box(LON + 0.001, LAT + 0.001, LON + 0.002, LAT + 0.002),
                                     box(LON + 0.01, LAT, LON + 0.011, LAT + 0.001)],
                           crs=4326)
    r = summarise_sites_bdot(sites, bud)["A"]
    assert r["bdot_industrial_m2"] > 0 and r["bdot_office_m2"] == 0 and r["bdot_n_buildings"] == 1


def make_cands(n, prefix, rng, dx=0.0):
    geoms, rows = [], []
    for i in range(n):
        x = LON + dx + rng.uniform(-0.15, 0.15)
        y = LAT + rng.uniform(-0.1, 0.1)
        geoms.append(box(x, y, x + 0.004, y + 0.003))
        rows.append({"cand_id": f"{prefix}{i:04d}", "city": "Lodz", "area_ha": 9.0,
                     "elev": rng.normal(200, 10), "ndvi_pre": rng.normal(0.7, 0.05),
                     "lst_pre": rng.normal(28, 2)})
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)


def test_dedupe():
    g = gpd.GeoDataFrame({"a": [1, 2, 3]}, geometry=[SITE, SITE.buffer(1e-6),
                                                      box(LON + 1, LAT, LON + 1.01, LAT + 0.01)],
                         crs=4326)
    assert len(detect.dedupe_sites(g)) == 2


def test_dominant_select_match_and_save(tmp_path):
    rng = np.random.default_rng(0)
    t = make_cands(30, "T", rng)
    t["onset"] = rng.integers(2018, 2022, len(t))
    t["completion"] = t["onset"] + 2
    c = make_cands(120, "C", rng, dx=0.05)
    site_m2 = t.to_crs(2180).area.iloc[0]
    fn = pd.DataFrame({"cand_id": t["cand_id"],
                       "bdot_residential_multi_m2": [0.3 * site_m2] * 20 + [0] * 10,
                       "bdot_industrial_m2": [0.02 * site_m2] * 20 + [0] * 10,
                       "osm_warehouse_logistics_m2": [0] * 20 + [0.4 * site_m2] * 5 + [0] * 5,
                       "osm_solar_share": [0] * 25 + [0.8] * 5})
    dom = classify.dominant_function(fn, t)
    tf = t.merge(dom, on="cand_id")
    summ = classify.function_summary(tf)
    assert summ.loc["residential_multi", "n_sites"] == 20
    assert summ.loc["warehouse_logistics", "n_sites"] == 5
    assert summ.loc["solar_pv", "n_sites"] == 5
    sel = classify.select_treated(tf, ["residential_multi"], n=15)
    assert len(sel) == 15 and (sel["function"] == "residential_multi").all()
    ctrl = classify.match_controls(sel, c, n_control=25)
    assert len(ctrl) == 25 and ctrl["cand_id"].is_unique
    assert ctrl["matched_to"].notna().sum() == 15
    out = classify.build_sites_final(sel, ctrl, out_path=tmp_path / "s.gpkg")
    back = gpd.read_file(tmp_path / "s.gpkg")
    assert set(back["group"]) == {"treated", "control"} and len(back) == 40
    assert back.loc[back.group == "control", "matched_to"].dropna().str.startswith("T").all()


def test_osm_gdf_summary_and_teryt():
    from f2c.function_osm import summarise_sites_osm_gdf, teryt_from_osm
    sites = gpd.GeoDataFrame({"cand_id": ["A"]}, geometry=[SITE], crs=4326)
    rows = [
        {"building": "apartments", "geometry": box(LON + 0.0005, LAT + 0.0005, LON + 0.0009, LAT + 0.0009)},
        {"building": "yes", "geometry": box(LON + 0.0015, LAT + 0.0005, LON + 0.0019, LAT + 0.0009)},
        {"landuse": "residential", "geometry": box(LON, LAT, LON + 0.004, LAT + 0.003)},
        {"power": "plant", "plant:source": "solar", "geometry": box(LON + 0.003, LAT, LON + 0.004, LAT + 0.003)},
        {"admin_level": "6", "teryt:terc": "1061", "geometry": box(LON - 1, LAT - 1, LON + 1, LAT + 1)},
    ]
    cols = ["building", "landuse", "power", "plant:source", "generator:source", "shop", "office",
            "amenity", "admin_level", "teryt:terc"]
    osm = gpd.GeoDataFrame([{c: r.get(c) for c in cols} | {"geometry": r["geometry"]} for r in rows],
                           geometry="geometry", crs=4326)
    out = summarise_sites_osm_gdf(sites, osm).set_index("cand_id").loc["A"]
    assert out["osm_n_buildings"] == 2
    assert out["osm_residential_multi_m2"] > 0
    assert 0.15 < out["osm_solar_share"] < 0.35
    assert out["osm_main_landuse"] == "residential"
    assert teryt_from_osm(sites, osm)["A"] == "1061"


def test_function_area_table():
    df = pd.DataFrame({"function": ["residential_multi", "residential_multi", "warehouse_logistics",
                                    "industrial", "solar_pv", None],
                       "area_ha": [5, 7, 10, 20, 30, 4], "function_share": [0.9] * 6})
    t = classify.function_area_table(classify.add_function_group(df)).set_index("function")
    assert list(t.index[:len(classify.GROUP_ORDER)]) == classify.GROUP_ORDER
    assert t.loc["industry", "number_of_sites"] == 1 and t.loc["warehouses", "number_of_sites"] == 1
    assert t.loc["warehouses", "avg_area"] == 10
    assert t.loc["offices", "number_of_sites"] == 0
    assert t.loc["solar_pv", "number_of_sites"] == 1
    assert t.loc["unspecified", "number_of_sites"] == 1
    assert t.loc["TOTAL", "number_of_sites"] == 6


# ---------------------------------------------------------------- pipeline (offline parts)
def test_pipeline_controls_states_panel(tmp_path, monkeypatch):
    from f2c import pipeline as P
    monkeypatch.setattr(P, "CTRL_DIR", tmp_path)
    city = ("Testowo", 51.75, 19.45, 3)
    buf = P.city_buffer(city)                       # EPSG:2180
    cx, cy = buf.centroid.x, buf.centroid.y
    farm = box(cx - 2000, cy - 2000, cx, cy)        # 4 km2 field
    house = box(cx - 1000, cy - 1000, cx - 990, cy - 990)
    tr = box(cx + 500, cy + 500, cx + 800, cy + 800)
    osm = gpd.GeoDataFrame({"building": [None, "house"], "landuse": ["farmland", None]},
                           geometry=[farm, house], crs=2180).to_crs(4326)
    treated = gpd.GeoDataFrame({"cand_id": ["testowo_T0000"], "city": ["Testowo"],
                                "city_slug": ["testowo"], "area_ha": [9.0], "onset": [2019],
                                "completion": [2021], "function": ["industrial"],
                                "function_share": [0.9]}, geometry=[tr], crs=2180).to_crs(4326)
    cands = P.control_candidates_city(city, osm, treated)
    # 8x8 = 64 cells in the field minus those within 300 m of the house
    assert 20 < len(cands) < 64
    c2180 = cands.to_crs(2180)
    assert (c2180.distance(house) >= 300 - 1e-6).all()
    assert (c2180.geometry.apply(lambda g: farm.buffer(0.01).contains(g))).all()   # CRS round-trip

    picked = P.pick_controls(treated, cands, 3)
    assert (picked["match_dist_km"] >= 2).all()          # MATCH_MIN_KM respected
    far_t = treated.copy(); far_t["geometry"] = [box(cx + 3000, cy + 3000, cx + 3300, cy + 3300)]
    far_t = far_t.set_crs(2180, allow_override=True).to_crs(4326)
    picked = P.pick_controls(far_t, cands, 3)
    assert len(picked) == 3 and picked["ctrl_id"].is_unique
    assert (picked["matched_to"] == "testowo_T0000").all()

    # panel long + datasets with state dummies
    sids = list(far_t["cand_id"]) + list(picked["ctrl_id"])
    wide = pd.DataFrame({"site_id": sids, "elev": 200.0,
                         **{f"lst_day_mean_{y}": 20.0 + (y >= 2021) * 3 for y in P.PANEL_YEARS},
                         **{f"precip_mm_{y}": 500.0 for y in P.PANEL_YEARS}})
    long = P.wide_to_long(wide)
    assert len(long) == len(sids) * len(P.PANEL_YEARS) and "elev" in long
    out = P.build_datasets(far_t, {"industrial": picked}, long, out_dir=tmp_path)
    df = out["industry"]
    t = df[df.treated == 1].set_index("year")
    assert t.loc[2018, "state"] == "pre" and t.loc[2019, "state"] == "construction"
    assert t.loc[2020, "d_construction"] == 1 and t.loc[2021, "d_post"] == 1
    assert t.loc[2025, "rel_year"] == 4 and (t["first_treat"] == 2019).all()
    c = df[df.treated == 0]
    assert (c["state"] == "control").all() and c[["d_pre", "d_construction", "d_post"]].sum().sum() == 0
    assert (tmp_path / "panel_industry.parquet").exists()


def test_states_without_construction_phase():
    from f2c import pipeline as P
    d = pd.DataFrame({"treated": 1, "onset": 2020.0, "completion": 2020.0, "year": [2019, 2020, 2021]})
    s = P.add_states(d)
    assert list(s["state"]) == ["pre", "post", "post"] and s["has_construction_phase"].sum() == 0
