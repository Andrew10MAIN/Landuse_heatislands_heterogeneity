"""Close-up maps of selected sites: polygons coloured by their surface heat excess over the
control fields of the same city, optionally on Esri World Imagery (needs internet + contextily).

Used for the presentation slide "Data sources and a close-up"; see notebook 05.
"""
from __future__ import annotations

import glob
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

FUNCTION_LABEL = {"warehouse_logistics": "Warehouse", "industrial": "Industry",
                  "residential_multi": "Multi-family", "residential_single": "Single-family"}

# Two windows with several functions next to each other (Wrocław west side)
PANELS = [
    {"title": "A. Wrocław: warehouses next to multi-family housing",
     "sites": ["wroclaw_T0041", "wroclaw_T0009"],
     "labels": {"wroclaw_T0041": (0.33, 0.90), "wroclaw_T0009": (0.62, 0.12)}},
    {"title": "B. Wrocław: warehouse, industry and single-family housing",
     "sites": ["wroclaw_T0008", "wroclaw_T0037", "wroclaw_T0058", "wroclaw_T0038"],
     "labels": {"wroclaw_T0037": (0.24, 0.80), "wroclaw_T0008": (0.76, 0.42),
                "wroclaw_T0038": (0.72, 0.93), "wroclaw_T0058": (0.62, 0.10)}},
]


def site_heat_excess(panel_dir) -> pd.DataFrame:
    """Per treated site: mean daytime LST minus the mean of control fields in the same city and
    year, before construction start (pre) and from completion on (post), °C."""
    files = [f for f in glob.glob(str(Path(panel_dir) / "panel_*.parquet"))]
    rows = []
    for f in files:
        p = pd.read_parquet(f)
        ctrl = (p[p.treated == 0].groupby(["city", "year"]).lst_day_mean.mean()
                .rename("ctrl").reset_index())
        t = p[p.treated == 1].merge(ctrl, on=["city", "year"], how="left")
        t["excess"] = t.lst_day_mean - t.ctrl
        pre = t[t.year < t.onset].groupby("site_id").excess.mean().rename("pre_excess")
        post = t[t.year >= t.completion].groupby("site_id").excess.mean().rename("post_excess")
        rows.append(pd.concat([pre, post], axis=1))
    out = pd.concat(rows)
    return out[~out.index.duplicated()]


def make_closeup(sites_gpkg, panel_dir, out_png, basemap=True, panels=PANELS,
                 vmin=-1.0, vmax=7.0, figsize=(7.6, 4.9), pad_m=350):
    sites = gpd.read_file(sites_gpkg)
    sites = sites[sites.group == "treated"].drop_duplicates("site_id").set_index("site_id")
    sites = sites.join(site_heat_excess(panel_dir))
    web = sites.to_crs(3857)
    cmap = matplotlib.colormaps["YlOrRd"]
    norm = Normalize(vmin, vmax)

    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    for ax, pnl in zip(np.atleast_1d(axes), panels):
        d = web.loc[[s for s in pnl["sites"] if s in web.index]]
        x0, y0, x1, y1 = d.total_bounds
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + pad_m
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
        if basemap:
            import contextily as cx_
            cx_.add_basemap(ax, source=cx_.providers.Esri.WorldImagery, crs=3857,
                            attribution_size=5)
        else:
            ax.set_facecolor("#e9ebe6")
        for sid, r in d.iterrows():
            col = cmap(norm(r.post_excess)) if pd.notna(r.post_excess) else "#cccccc"
            gpd.GeoSeries([r.geometry], crs=3857).plot(ax=ax, color=col, alpha=0.75,
                                                       edgecolor="#191919", linewidth=0.8)
            p = r.geometry.representative_point()
            # label pushed away from the window centre, with a leader line
            dx, dy = p.x - cx, p.y - cy
            n = max(np.hypot(dx, dy), 1.0)
            lx = np.clip(p.x + dx / n * half * 0.45, cx - half * 0.72, cx + half * 0.72)
            ly = np.clip(p.y + dy / n * half * 0.45, cy - half * 0.80, cy + half * 0.85)
            if sid in pnl.get("labels", {}):           # manual position, axes fraction
                fx, fy = pnl["labels"][sid]
                lx, ly = cx - half + 2 * half * fx, cy - half + 2 * half * fy
            ax.annotate(f"{FUNCTION_LABEL.get(r.function, r.function)}, {r.area_ha:.0f} ha, "
                        f"built {int(r.completion)}\n"
                        f"{r.pre_excess:+.1f} → {r.post_excess:+.1f} °C",
                        (p.x, p.y), xytext=(lx, ly), ha="center", va="center", fontsize=7,
                        color="#191919",
                        arrowprops=dict(arrowstyle="-", color="white", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        # 500 m scale bar
        sx, sy = cx - half + 120, cy - half + 120
        ax.plot([sx, sx + 500], [sy, sy], color="white", lw=3)
        ax.text(sx + 250, sy + 90, "500 m", color="white", ha="center", fontsize=7,
                fontweight="bold")
        ax.set_title(pnl["title"], fontsize=8.5, loc="left")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.03, aspect=45)
    cb.set_label("Daytime LST after completion minus control fields of the same city and year, °C"
                 "  (labels: before construction → after completion)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


def replace_picture_in_pptx(pptx_path, png_path, shape_name="ORTHO_CLOSEUP"):
    """Swap the image of the picture named `shape_name` in a .pptx (keeps size/position)."""
    from pptx import Presentation
    prs = Presentation(pptx_path)
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    emb = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    done = 0
    for slide in prs.slides:
        for sh in slide.shapes:
            if sh.name == shape_name:
                _, rid = slide.part.get_or_add_image_part(str(png_path))
                sh._element.find(f".//{ns}blip").set(emb, rid)
                done += 1
    prs.save(pptx_path)
    return done
