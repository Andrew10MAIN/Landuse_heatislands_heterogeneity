"""Combine OSM + BDOT10k function, summarise, select treated function and match controls."""
import json

import numpy as np
import pandas as pd

from . import config as C
from .function_osm import (CATEGORIES, admin_teryt, fetch_site_osm, summarise_site_osm)
from . import function_bdot as B


# --------------------------------------------------------------------------------------
# Function table
# --------------------------------------------------------------------------------------
def osm_function_table(sites, id_col: str = "cand_id", progress: bool = True) -> pd.DataFrame:
    cache = C.RAW_FUNCTION / "osm_cache"
    rows = []
    for i, r in enumerate(sites.itertuples()):
        sid = getattr(r, id_col)
        try:
            data = fetch_site_osm(sid, r.geometry, cache)
            rows.append({id_col: sid, **summarise_site_osm(r.geometry, data)})
        except Exception as e:
            print(f"[OSM] {sid}: {e}")
            rows.append({id_col: sid})
        if progress and (i + 1) % 25 == 0:
            print(f"[OSM] {i + 1}/{len(sites)}")
    return pd.DataFrame(rows)


def osm_function_table_pbf(sites, id_col: str = "cand_id", pbf_path=None) -> pd.DataFrame:
    """OSM function from the local PBF snapshot (no Overpass)."""
    from .function_osm import load_osm_from_pbf, summarise_sites_osm_gdf
    from .function_osm import teryt_from_osm
    osm = load_osm_from_pbf(sites, pbf_path)
    print(f"[OSM-PBF] {len(osm)} polygons read for {len(sites)} sites")
    out = summarise_sites_osm_gdf(sites, osm, id_col)
    out["teryt_pow"] = out[id_col].map(teryt_from_osm(sites, osm, id_col))
    return out


def bdot_function_table(sites, id_col: str = "cand_id", teryt=None) -> pd.DataFrame:
    """Downloads BDOT10k per powiat and sums building footprints per category.
    teryt: Series {site_id: 4-digit powiat TERYT} (e.g. from function_osm.teryt_from_osm);
    if None, TERYT is looked up via Overpass."""
    s = sites.copy()
    if teryt is not None:
        s["teryt_pow"] = s[id_col].map(teryt)
    else:
        tcache_f = C.RAW_FUNCTION / "teryt_cache.json"
        tcache = json.loads(tcache_f.read_text()) if tcache_f.exists() else {}
        pts = s.geometry.representative_point()
        s["teryt_pow"] = [admin_teryt(p.y, p.x, tcache) for p in pts]
        tcache_f.parent.mkdir(parents=True, exist_ok=True)
        tcache_f.write_text(json.dumps(tcache))

    s2180 = s.to_crs(2180).rename(columns={id_col: "site_id"})
    out = {}
    for terc, grp in s2180.groupby("teryt_pow"):
        if not terc:
            continue
        z = B.download_powiat(terc)
        if z is None:
            continue
        try:
            bud = B.categorise_buildings(B.read_buildings(z, bbox_2180=tuple(grp.total_bounds)))
        except Exception as e:
            print(f"[BDOT] {terc}: {e}")
            continue
        out.update(B.summarise_sites_bdot(grp, bud))
        print(f"[BDOT] powiat {terc}: {len(grp)} sites, {len(bud)} buildings in bbox")
    df = pd.DataFrame.from_dict(out, orient="index").rename_axis(id_col).reset_index()
    return s[[id_col, "teryt_pow"]].merge(df, on=id_col, how="left")


def dominant_function(df: pd.DataFrame, sites, id_col: str = "cand_id") -> pd.DataFrame:
    """Per site: shares by category for each source, chosen source, dominant category."""
    area = sites.to_crs(2180).set_index(id_col).geometry.area.rename("site_m2")
    d = df.set_index(id_col).join(area)
    rows = []
    known = [c for c in CATEGORIES if c != "unknown"]
    for sid, r in d.iterrows():
        rec = {id_col: sid}
        tot = {}
        for src in ("bdot", "osm"):
            vals = {c: float(r.get(f"{src}_{c}_m2", 0) or 0) for c in CATEGORIES}
            tot[src] = sum(vals.values())
            known_tot = sum(vals[c] for c in known)
            rec[f"{src}_building_cover"] = tot[src] / r["site_m2"]
            rec[f"{src}_dominant"] = (max(known, key=lambda c: vals[c]) if known_tot > 0
                                      else None)
            rec[f"{src}_dominant_share"] = (vals[rec[f"{src}_dominant"]] / tot[src]
                                            if known_tot > 0 else np.nan)
        # BDOT is the official register; OSM fills in when BDOT has (almost) nothing
        src = "bdot" if rec["bdot_building_cover"] >= C.MIN_BUILDING_COVER else "osm"
        rec["function_source"] = src
        rec["function"] = rec[f"{src}_dominant"]
        rec["function_share"] = rec[f"{src}_dominant_share"]
        rec["building_cover"] = rec[f"{src}_building_cover"]
        rec["sources_agree"] = (rec["bdot_dominant"] == rec["osm_dominant"]
                                if rec["bdot_dominant"] and rec["osm_dominant"] else np.nan)
        solar = float(r.get("osm_solar_share", 0) or 0)
        rec["osm_solar_share"] = solar
        if solar >= 0.3:
            rec["function"] = "solar_pv"
        elif rec["building_cover"] < C.MIN_BUILDING_COVER:
            rec["function"] = "no_buildings"   # roads, parking, PV, still-empty plots ...
        rec["osm_main_landuse"] = r.get("osm_main_landuse")
        rows.append(rec)
    return pd.DataFrame(rows)


def function_summary(treated_fn) -> pd.DataFrame:
    g = treated_fn.groupby("function", dropna=False)
    s = g.agg(n_sites=("cand_id", "size"), area_ha=("area_ha", "sum"),
              n_clean=("function_share", lambda x: int((x >= C.MIN_FUNCTION_SHARE).sum())),
              median_onset=("onset", "median"), median_completion=("completion", "median"))
    return s.sort_values("n_sites", ascending=False)


# --------------------------------------------------------------------------------------
# Selection + matching
# --------------------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def select_treated(treated_fn, functions=None, n=None, seed=C.RANDOM_SEED):
    functions = functions or C.TREATED_FUNCTIONS
    n = n or C.N_TREATED
    t = treated_fn[treated_fn["function"].isin(functions)
                   & (treated_fn["function_share"] >= C.MIN_FUNCTION_SHARE)
                   & (treated_fn["building_cover"] >= C.MIN_BUILDING_COVER)]
    if len(t) > n:   # keep onset-year mix: sample proportionally within onset cohorts
        t = (t.groupby("onset", group_keys=False)
              .apply(lambda g: g.sample(max(1, round(n * len(g) / len(t))), random_state=seed)))
        t = t.sample(min(n, len(t)), random_state=seed)
    return t.reset_index(drop=True)


def match_controls(treated, controls, n_control=None, covars=("elev", "ndvi_pre", "lst_pre"),
                   seed=C.RANDOM_SEED):
    """Greedy 1:1 nearest-covariate matching within MATCH_MIN_KM..MATCH_MAX_KM, no replacement.
    Extra controls (n_control > n_treated) are added as next-best unmatched candidates."""
    n_control = n_control or C.N_CONTROL
    rng = np.random.default_rng(seed)
    tc = treated.geometry.to_crs(2180).centroid.to_crs(4326)
    cc = controls.geometry.to_crs(2180).centroid.to_crs(4326)
    covars = [c for c in covars if c in treated and c in controls]
    allv = pd.concat([treated[covars], controls[covars]])
    mu, sd = allv.mean(), allv.std().replace(0, 1)
    tz = ((treated[covars] - mu) / sd).to_numpy()
    cz = ((controls[covars] - mu) / sd).to_numpy()
    used, pairs, dists = set(), {}, {}
    for i in rng.permutation(len(treated)):
        d_km = _haversine_km(tc.y.iloc[i], tc.x.iloc[i], cc.y.to_numpy(), cc.x.to_numpy())
        ok = (d_km >= C.MATCH_MIN_KM) & (d_km <= C.MATCH_MAX_KM)
        ok &= ~np.isin(np.arange(len(controls)), list(used))
        if not ok.any():
            continue
        score = np.nanmean((cz - tz[i]) ** 2, axis=1) ** 0.5 + 0.02 * d_km  # covariates + proximity
        score[~ok] = np.inf
        j = int(np.nanargmin(score))
        used.add(j); pairs[j] = treated["cand_id"].iloc[i]; dists[j] = d_km[j]
    ctrl = controls.iloc[list(pairs)].copy()
    ctrl["matched_to"] = [pairs[j] for j in pairs]
    ctrl["match_dist_km"] = [dists[j] for j in pairs]
    if len(ctrl) < n_control:        # top up with nearest unused candidates to any treated
        rest = controls.drop(controls.index[list(used)])
        if len(rest):
            dmin = np.array([_haversine_km(tc.y.to_numpy(), tc.x.to_numpy(), p.y, p.x).min()
                             for p in rest.geometry.to_crs(2180).centroid.to_crs(4326)])
            rest = rest.assign(match_dist_km=dmin, matched_to=None)
            rest = rest[(dmin <= C.MATCH_MAX_KM)].sort_values("match_dist_km")
            ctrl = pd.concat([ctrl, rest.head(n_control - len(ctrl))])
    return ctrl.head(n_control).reset_index(drop=True)


def balance_table(treated, controls, covars=("elev", "ndvi_pre", "lst_pre")):
    """Means and standardised mean differences (|SMD| < 0.1-0.25 = acceptable balance)."""
    rows = []
    for v in covars:
        if v not in treated or v not in controls:
            continue
        mt, mc = treated[v].mean(), controls[v].mean()
        sd = np.sqrt((treated[v].var() + controls[v].var()) / 2)
        rows.append({"covariate": v, "treated_mean": mt, "control_mean": mc,
                     "smd": (mt - mc) / sd if sd else np.nan})
    return pd.DataFrame(rows)


def build_sites_final(treated_sel, controls_sel, out_path=C.SITES_FINAL):
    import geopandas as gpd
    t = treated_sel.copy()
    t["group"] = "treated"
    t["site_id"] = [f"T{i:03d}" for i in range(1, len(t) + 1)]
    idmap = dict(zip(t["cand_id"], t["site_id"]))
    c = controls_sel.copy()
    c["group"] = "control"
    c["site_id"] = [f"C{i:03d}" for i in range(1, len(c) + 1)]
    c["matched_to"] = c["matched_to"].map(idmap)
    c["function"] = "field"
    c["onset"] = pd.NA
    c["completion"] = pd.NA
    cols = ["site_id", "group", "cand_id", "city", "function", "function_share", "onset",
            "completion", "area_ha", "elev", "ndvi_pre", "lst_pre", "matched_to",
            "match_dist_km", "geometry"]
    out = pd.concat([t, c], ignore_index=True)
    out = gpd.GeoDataFrame(out[[k for k in cols if k in out.columns]], geometry="geometry",
                           crs=4326)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_file(out_path, layer="sites", driver="GPKG")
    print(f"Saved {len(t)} treated + {len(c)} control sites -> {out_path}")
    return out


# --------------------------------------------------------------------------------------
# Function groups used for the sample-size decision (English labels)
# --------------------------------------------------------------------------------------
FUNCTION_GROUPS = {
    "industrial": "industry", "warehouse_logistics": "warehouses",
    "office": "offices",
    "residential_single": "single_family_residential",
    "residential_multi": "multi_family_residential",
    "commercial": "retail",
    "public": "other_services",
    # outside the six groups - kept visible so nothing silently disappears
    "agricultural": "agricultural", "other": "other_buildings_garages_sheds",
    "solar_pv": "solar_pv", "no_buildings": "no_buildings_roads_yards",
}
FUNCTION_GROUPS_PL = FUNCTION_GROUPS          # backwards-compatible alias
GROUP_ORDER = ["industry", "warehouses", "offices", "single_family_residential",
               "multi_family_residential", "retail", "other_services"]


def add_function_group(df, col: str = "function"):
    """Adds column `function_group` with the English group label."""
    out = df.copy()
    out["function_group"] = out[col].map(FUNCTION_GROUPS).fillna("unspecified")
    return out


add_function_pl = add_function_group          # backwards-compatible alias


def function_area_table(df, col: str = "function_group", area_col: str = "area_ha",
                        min_share: float | None = None) -> pd.DataFrame:
    """function | number_of_sites | min_area | avg_area | max_area (ha).
    The six main groups always appear (0 if absent), other categories follow."""
    d = df if min_share is None else df[df["function_share"] >= min_share]
    t = (d.groupby(col)[area_col].agg(number_of_sites="size", min_area="min",
                                      avg_area="mean", max_area="max"))
    order = GROUP_ORDER + sorted(i for i in t.index if i not in GROUP_ORDER)
    t = t.reindex(order)
    t["number_of_sites"] = t["number_of_sites"].fillna(0).astype(int)
    t = t.round(2).rename_axis("function").reset_index()
    total = pd.DataFrame([{"function": "TOTAL", "number_of_sites": int(t.number_of_sites.sum()),
                           "min_area": d[area_col].min(), "avg_area": d[area_col].mean(),
                           "max_area": d[area_col].max()}]).round(2)
    return pd.concat([t, total], ignore_index=True)
