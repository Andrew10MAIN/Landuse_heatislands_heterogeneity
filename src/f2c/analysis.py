"""DiD analysis of field -> built-up conversion on daytime LST (4 studies).

For each dataset in 01_data/preprocessed/panel_<study>.parquet:
  1. parallel trends   - raw yearly means (treated vs control) + raw gap in event time
  2. TWFE DiD          - 3 specs, SE clustered by site
       S1: Y ~ D + site FE + year FE
       S2: S1 + weather (precip, air temp, wind, soil moisture, radiation)
       S3: Y ~ D + weather + site FE + city x year FE   (main: controls compared within city)
     + TWFE event study (S3 controls), reference year = -1
  3. staggered adoption - Callaway & Sant'Anna (2021) ATT(g,t) with never-treated controls,
     universal base period g-1, outcome de-meaned by the city x year mean of controls,
     aggregated by event time / cohort / overall; site-cluster bootstrap CIs
  4. spatial placebo   - only control sites; 35% randomly "treated" with onsets drawn from
     the real treated onsets; S3 estimated R times -> randomisation distribution vs real effect
D = 1 for treated sites from the onset year on (construction + post).
Outputs -> 03_presentation/01_materials/<study>/ (PNG + CSV + MD) and a cross-study summary.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

STUDIES = ["single_family", "multi_family", "industry", "warehouses"]
STUDY_LABEL = {"single_family": "Single-family housing", "multi_family": "Multi-family housing",
               "industry": "Industry", "warehouses": "Warehouses"}
# panels written before the English renaming used Polish file names
LEGACY_FILES = {"single_family": "mieszkaniowka_jednorodzinna",
                "multi_family": "mieszkaniowka_wielorodzinna",
                "industry": "przemysl", "warehouses": "magazyny"}
OUTCOMES = {"lst_day_mean": "Daytime LST – annual mean (°C)",
            "lst_day_jja": "Daytime LST – summer, Jun–Aug (°C)"}
PRIMARY = "lst_day_mean"
WEATHER = ["precip_mm", "t2m_c", "wind_ms", "soil_moist", "solar_mj_m2"]
EVENT_MIN, EVENT_MAX = -6, 6          # binned at the ends
ANTICIPATION = 1                      # Dynamic World detects construction ~1 year late:
                                      # year -1 is already partly treated -> reference = -2

# reference palette (dataviz skill): slot 1 blue, slot 2 orange; text inks
C_TREAT, C_CTRL, C_ACCENT = "#257de0", "#f47230", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200})


# ======================================================================================
# data
# ======================================================================================
def panel_path(study, data_dir):
    p = Path(data_dir) / f"panel_{study}.parquet"
    if not p.exists() and study in LEGACY_FILES:
        p = Path(data_dir) / f"panel_{LEGACY_FILES[study]}.parquet"
    return p


def load(study, data_dir):
    df = pd.read_parquet(panel_path(study, data_dir))
    df["D"] = ((df["treated"] == 1) & (df["year"] >= df["onset"])).astype(int)
    df["D_ant"] = ((df["treated"] == 1) & (df["year"] >= df["onset"] - ANTICIPATION)).astype(int)
    df["rel"] = np.where(df["treated"] == 1, df["year"] - df["onset"], np.nan)
    df["city_year"] = df["city"].astype(str) + "_" + df["year"].astype(str)
    return df


# ======================================================================================
# TWFE
# ======================================================================================
def _ols_fe(df, y, x_cols, fe_cols, cluster="site_id"):
    d = df.dropna(subset=[y] + x_cols).copy()
    X = d[x_cols].astype(float)
    for fe in fe_cols:
        X = X.join(pd.get_dummies(d[fe], prefix=fe, drop_first=True, dtype=float))
    X = sm.add_constant(X, has_constant="add")
    groups = pd.factorize(d[cluster])[0]
    res = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return res, d


def twfe_table(df, outcomes=OUTCOMES):
    specs = {"S1: site FE + year FE": (["D"], ["site_id", "year"]),
             "S2: S1 + weather": (["D"] + WEATHER, ["site_id", "year"]),
             "S3: site FE + city×year FE + weather": (["D"] + WEATHER, ["site_id", "city_year"]),
             "S4: S3, treated from year before onset (anticipation)": (["D_ant"] + WEATHER,
                                                              ["site_id", "city_year"])}
    rows = []
    for y in outcomes:
        for name, (x, fe) in specs.items():
            res, d = _ols_fe(df, y, x, fe)
            k = x[0]
            ci = res.conf_int().loc[k]
            rows.append({"outcome": y, "spec": name, "coef": res.params[k], "se": res.bse[k],
                         "ci_low": ci[0], "ci_high": ci[1], "p": res.pvalues[k],
                         "n_obs": int(res.nobs), "n_sites": d["site_id"].nunique(),
                         "n_treated": d.loc[d.treated == 1, "site_id"].nunique()})
    return pd.DataFrame(rows)


def event_study_twfe(df, y=PRIMARY):
    d = df.copy()
    rel = d["rel"].clip(EVENT_MIN, EVENT_MAX)
    cols = []
    ref = -1 - ANTICIPATION
    for k in range(EVENT_MIN, EVENT_MAX + 1):
        if k == ref:
            continue
        c = f"ev_{k}"
        d[c] = ((d["treated"] == 1) & (rel == k)).astype(int)
        cols.append(c)
    res, _ = _ols_fe(d, y, cols + WEATHER, ["site_id", "city_year"])
    ci = res.conf_int()
    out = pd.DataFrame({"event_time": [int(c.split("_")[1]) for c in cols],
                        "coef": res.params[cols].values, "ci_low": ci.loc[cols, 0].values,
                        "ci_high": ci.loc[cols, 1].values, "p": res.pvalues[cols].values})
    out = pd.concat([out, pd.DataFrame([{"event_time": ref, "coef": 0.0, "ci_low": 0.0,
                                         "ci_high": 0.0, "p": np.nan}])])
    return out.sort_values("event_time").reset_index(drop=True)


# ======================================================================================
# Callaway & Sant'Anna (never-treated controls, universal base g-1)
# ======================================================================================
def _adjusted_wide(df, y):
    """Outcome minus the city x year mean of control sites -> controls compared within city."""
    ctrl_mean = df[df.treated == 0].groupby(["city", "year"])[y].mean().rename("cm")
    d = df.join(ctrl_mean, on=["city", "year"])
    d["y_adj"] = d[y] - d["cm"]
    wide = d.pivot_table(index="site_id", columns="year", values="y_adj")
    meta = d.drop_duplicates("site_id").set_index("site_id")[["treated", "onset"]]
    return wide, meta.loc[wide.index]


def _cs_cells(Y, years, treated_mask, onset, ctrl_mask):
    """ATT(g,t) and cell sizes for a given sample (rows of Y)."""
    yr_idx = {y: i for i, y in enumerate(years)}
    cells = []
    for g in np.unique(onset[treated_mask]):
        g = int(g)
        b = g - 1 - ANTICIPATION
        if b not in yr_idx:
            continue
        base = yr_idx[b]
        tg = treated_mask & (onset == g)
        for t in years:
            if t == b:
                continue
            ti = yr_idx[t]
            dt = Y[tg, ti] - Y[tg, base]
            dc = Y[ctrl_mask, ti] - Y[ctrl_mask, base]
            dt, dc = dt[~np.isnan(dt)], dc[~np.isnan(dc)]
            if len(dt) == 0 or len(dc) == 0:
                continue
            cells.append((g, t, t - g, dt.mean() - dc.mean(), len(dt)))
    return pd.DataFrame(cells, columns=["g", "t", "e", "att", "n"])


def _aggregate(cells):
    cells = cells.copy()
    cells["e_b"] = cells["e"].clip(EVENT_MIN, EVENT_MAX)
    ev = cells.groupby("e_b").apply(lambda x: np.average(x.att, weights=x.n), include_groups=False)
    post = cells[cells.e >= 0]          # effect after detected onset; base = g-1-ANTICIPATION
    overall = np.average(post.att, weights=post.n) if len(post) else np.nan
    coh = post.groupby("g").apply(lambda x: np.average(x.att, weights=x.n), include_groups=False)
    return ev, overall, coh


def callaway_santanna(df, y=PRIMARY, B=499, seed=42):
    wide, meta = _adjusted_wide(df, y)
    years = list(wide.columns)
    Y = wide.to_numpy()
    tr = (meta["treated"] == 1).to_numpy()
    on = meta["onset"].fillna(0).to_numpy()
    cells = _cs_cells(Y, years, tr, on, ~tr)
    ev, overall, coh = _aggregate(cells)

    rng = np.random.default_rng(seed)
    ti, ci_ = np.where(tr)[0], np.where(~tr)[0]
    boot_ev, boot_all, boot_coh = [], [], []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ti, len(ti)), rng.choice(ci_, len(ci_))])
        c = _cs_cells(Y[idx], years, tr[idx], on[idx], ~tr[idx])
        e, o, h = _aggregate(c)
        boot_ev.append(e); boot_all.append(o); boot_coh.append(h)
    be = pd.DataFrame(boot_ev)
    bh = pd.DataFrame(boot_coh)
    q = lambda s: (np.nanpercentile(s, 2.5), np.nanpercentile(s, 97.5))
    ev_df = pd.DataFrame({"event_time": ev.index.astype(int), "att": ev.values,
                          "ci_low": [q(be[k])[0] for k in ev.index],
                          "ci_high": [q(be[k])[1] for k in ev.index]})
    coh_df = pd.DataFrame({"cohort": coh.index.astype(int), "att": coh.values,
                           "ci_low": [q(bh[k])[0] for k in coh.index],
                           "ci_high": [q(bh[k])[1] for k in coh.index],
                           "n_sites": [int(((meta.onset == g) & (meta.treated == 1)).sum())
                                       for g in coh.index]})
    lo, hi = q(np.array(boot_all))
    se = np.nanstd(boot_all, ddof=1)
    pre = ev_df[ev_df.event_time < -1 - ANTICIPATION]
    summary = {"outcome": y, "att_overall": overall, "ci_low": lo, "ci_high": hi, "se_boot": se,
               "pre_mean_att": pre["att"].mean() if len(pre) else np.nan,
               "n_treated": int(tr.sum()), "n_controls": int((~tr).sum()), "B": B,
               "anticipation": ANTICIPATION}
    return summary, ev_df, coh_df


# ======================================================================================
# spatial placebo (randomisation among control sites)
# ======================================================================================
def spatial_placebo(df, y=PRIMARY, R=500, share=0.35, seed=7):
    ctrl = df[df.treated == 0].copy()
    sites = ctrl["site_id"].unique()
    onsets = df.loc[df.treated == 1].drop_duplicates("site_id")["onset"].to_numpy()
    n_fake = max(2, int(round(share * len(sites))))
    rng = np.random.default_rng(seed)
    # pre-build FE design once (only D changes between draws)
    d = ctrl.dropna(subset=[y] + WEATHER).copy()
    base = d[WEATHER].astype(float)
    for fe in ["site_id", "city_year"]:
        base = base.join(pd.get_dummies(d[fe], prefix=fe, drop_first=True, dtype=float))
    base = sm.add_constant(base, has_constant="add").to_numpy()
    yv = d[y].astype(float).to_numpy()
    site_arr, year_arr = d["site_id"].to_numpy(), d["year"].to_numpy()
    coefs = []
    for _ in range(R):
        fake = rng.choice(sites, n_fake, replace=False)
        fon = dict(zip(fake, rng.choice(onsets, n_fake, replace=True)))
        Dv = np.array([1.0 if s in fon and yr >= fon[s] else 0.0
                       for s, yr in zip(site_arr, year_arr)])
        X = np.column_stack([Dv, base])
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        coefs.append(beta[0])
    return np.array(coefs), n_fake, len(sites)


# ======================================================================================
# figures
# ======================================================================================
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_parallel_trends(df, study, out, y=PRIMARY):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    m = df.groupby(["year", "treated"])[y].mean().unstack()
    ax = axes[0]
    on = df.loc[df.treated == 1, "onset"]
    ax.axvspan(on.min() - 0.5, on.max() + 0.5, color="#efefef", zorder=0)
    ax.text(on.min() - 0.3, ax.get_ylim()[1] if False else m.max().max() + 0.3,
            "construction start years", color=INK2, fontsize=8, va="bottom")
    ax.plot(m.index, m[1], color=C_TREAT, lw=2, marker="o", ms=4,
            label=f"treated (n={df[df.treated == 1].site_id.nunique()})")
    ax.plot(m.index, m[0], color=C_CTRL, lw=2, marker="o", ms=4,
            label=f"controls – fields (n={df[df.treated == 0].site_id.nunique()})")
    ax.set_title("A. Annual means, calendar time", loc="left", fontsize=10)
    ax.set_ylabel(OUTCOMES[y]); ax.legend(loc="upper left", fontsize=8)
    # B: raw gap in event time (treated minus same city-year control mean)
    cm = df[df.treated == 0].groupby(["city", "year"])[y].mean().rename("cm")
    t = df[df.treated == 1].join(cm, on=["city", "year"])
    t["gap"] = t[y] - t["cm"]
    g = t.groupby(t["rel"].clip(EVENT_MIN, EVENT_MAX))["gap"].agg(["mean", "sem", "count"])
    ax = axes[1]
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(-0.5, color=INK2, lw=1, ls="--")
    ax.fill_between(g.index, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"],
                    color=C_TREAT, alpha=0.15, lw=0)
    ax.plot(g.index, g["mean"], color=C_TREAT, lw=2, marker="o", ms=4)
    ax.set_title("B. Raw gap: treated − controls (same city and year)", loc="left",
                 fontsize=10)
    ax.set_xlabel("years relative to construction start (end bins pooled)")
    ax.set_ylabel("gap (°C)")
    fig.suptitle(f"{STUDY_LABEL[study]} – parallel trends", x=0.01, ha="left",
                 fontsize=12, color=INK)
    _save(fig, out / "fig1_parallel_trends.png")


def _event_plot(ax, x, est, lo, hi, color, label=None):
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(-0.5 - ANTICIPATION, color=INK2, lw=1, ls=":")
    ax.axvline(-0.5, color=INK2, lw=1, ls="--")
    ax.vlines(x, lo, hi, color=color, lw=2)
    ax.plot(x, est, "o", color=color, ms=7, mec="white", mew=1.5, label=label)


def fig_event_twfe(es, study, out, y=PRIMARY):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    _event_plot(ax, es.event_time, es.coef, es.ci_low, es.ci_high, C_TREAT)
    ax.set_xlabel(f"years relative to detected construction start (ref. = {-1 - ANTICIPATION}; "
                  "year −1 = anticipation; end bins pooled)")
    ax.set_ylabel(f"effect on {OUTCOMES[y].split(' (')[0]} (°C)")
    ax.set_title(f"{STUDY_LABEL[study]} – TWFE event study (site FE + city×year FE + weather), "
                 "95% CI", loc="left", fontsize=10)
    _save(fig, out / "fig2_event_study_twfe.png")


def fig_cs(summary, ev, coh, study, out, y=PRIMARY):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    _event_plot(ax, ev.event_time, ev.att, ev.ci_low, ev.ci_high, C_ACCENT)
    ax.set_xlabel(f"years relative to detected construction start (base = {-1 - ANTICIPATION}, "
                  "1-year anticipation)")
    ax.set_ylabel("ATT (°C)")
    ax.set_title(f"A. Callaway–Sant'Anna: ATT by event time, bootstrap 95% CI\n"
                 f"overall ATT = {summary['att_overall']:.2f}°C "
                 f"[{summary['ci_low']:.2f}; {summary['ci_high']:.2f}]",
                 loc="left", fontsize=10)
    ax = axes[1]
    ax.axhline(0, color=INK2, lw=1)
    lab = [f"{int(c)}\nn={int(n)}" for c, n in zip(coh.cohort, coh.n_sites)]
    ax.bar(lab, coh.att, color=C_ACCENT, width=0.6)
    ax.vlines(lab, coh.ci_low, coh.ci_high, color=INK, lw=1.2)
    ax.set_xlabel("cohort (construction start year), n = number of sites")
    ax.set_ylabel("ATT after start (°C)")
    ax.set_title("B. ATT by cohort", loc="left", fontsize=10)
    fig.suptitle(f"{STUDY_LABEL[study]} – staggered adoption", x=0.01, ha="left", fontsize=12)
    _save(fig, out / "fig3_staggered_cs.png")


def fig_placebo(coefs, actual, p, n_fake, n_sites, study, out, y=PRIMARY):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(coefs, bins=40, color=C_CTRL, alpha=0.85, edgecolor="white", linewidth=0.8)
    ax.axvline(actual, color=C_TREAT, lw=2.5)
    ax.text(actual, ax.get_ylim()[1] * 0.92, f"  actual effect\n  {actual:.2f}°C",
            color=INK, fontsize=9, va="top")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("estimated 'effect' under random assignment (°C)")
    ax.set_ylabel("number of draws")
    ax.set_title(f"{STUDY_LABEL[study]} – spatial placebo: {n_fake} of {n_sites} control fields "
                 f"pseudo-treated\n{len(coefs)} draws, spec. S3; "
                 f"randomisation p = {p:.3f}", loc="left", fontsize=10)
    _save(fig, out / "fig4_placebo_spatial.png")


def fig_summary(rows, out):
    d = rows.copy()
    labels = [f"{STUDY_LABEL[s]}" for s in STUDIES if s in set(d.study)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    methods = [("TWFE S3", C_TREAT, -0.2), ("TWFE S4 (anticipation)", C_CTRL, 0.0),
               ("Callaway–Sant'Anna", C_ACCENT, 0.2)]
    for ax, (y, ylab) in zip(axes, OUTCOMES.items()):
        for meth, col, off in methods:
            s = d[(d.outcome == y) & (d.method == meth)].set_index("study").reindex(
                [x for x in STUDIES if x in set(d.study)])
            pos = np.arange(len(s)) + off
            ax.hlines(pos, s.ci_low, s.ci_high, color=col, lw=2)
            ax.plot(s.est, pos, "o", color=col, ms=7, mec="white", mew=1.5, label=meth)
            for p_, v, hi_ in zip(pos, s.est, s.ci_high):
                ax.text(hi_ + 0.08, p_, f"{v:.2f}", ha="left", va="center", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("effect of field → built-up (°C), 95% CI")
        ax.set_title(ylab, loc="left", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Effect of converting fields to built-up land on daytime land surface temperature",
                 x=0.01, ha="left", fontsize=12)
    _save(fig, out / "fig0_summary_coefficients.png")


# ======================================================================================
# runner
# ======================================================================================
def _md_table(df, floatfmt=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def run_study(study, data_dir, out_root, B=499, R=500):
    out = Path(out_root) / study
    out.mkdir(parents=True, exist_ok=True)
    df = load(study, data_dir)

    fig_parallel_trends(df, study, out)
    tw = twfe_table(df); tw.insert(0, "study", study)
    tw.to_csv(out / "table_twfe.csv", index=False)
    es = event_study_twfe(df); es.to_csv(out / "table_event_study_twfe.csv", index=False)
    fig_event_twfe(es, study, out)

    cs_rows = []
    for y in OUTCOMES:
        s, ev, coh = callaway_santanna(df, y, B=B)
        cs_rows.append(s)
        if y == PRIMARY:
            ev.to_csv(out / "table_cs_event.csv", index=False)
            coh.to_csv(out / "table_cs_cohort.csv", index=False)
            fig_cs(s, ev, coh, study, out)
    cs = pd.DataFrame(cs_rows); cs.insert(0, "study", study)
    cs.to_csv(out / "table_cs_overall.csv", index=False)

    actual = tw[(tw.outcome == PRIMARY) & tw.spec.str.startswith("S3")].coef.iloc[0]
    coefs, n_fake, n_sites = spatial_placebo(df, PRIMARY, R=R)
    p = float(np.mean(np.abs(coefs) >= abs(actual)))
    pl = pd.DataFrame({"study": [study], "actual_S3": [actual], "placebo_mean": [coefs.mean()],
                       "placebo_sd": [coefs.std(ddof=1)], "placebo_p95_abs":
                       [np.percentile(np.abs(coefs), 95)], "p_randomization": [p],
                       "n_fake_treated": [n_fake], "n_control_sites": [n_sites], "R": [len(coefs)]})
    pl.to_csv(out / "table_placebo_spatial.csv", index=False)
    fig_placebo(coefs, actual, p, n_fake, n_sites, study, out)
    cs_prim = cs[cs.outcome == PRIMARY].iloc[0]
    run_study.last = {"df": df, "es": es, "cs_ev": pd.read_csv(out / "table_cs_event.csv"),
                      "cs": cs_prim, "coefs": coefs, "actual": actual, "p": p,
                      "n_fake": n_fake, "n_sites": n_sites}

    md = [f"# {STUDY_LABEL[study]}", "",
          f"Treated: {df[df.treated == 1].site_id.nunique()} sites, controls: "
          f"{df[df.treated == 0].site_id.nunique()} fields, years {df.year.min()}–{df.year.max()}.", "",
          "## TWFE DiD (SE clustered by site)", _md_table(tw.drop(columns="study")), "",
          "## Callaway–Sant'Anna (overall ATT, bootstrap 95% CI)", _md_table(cs.drop(columns="study")),
          "", "## Spatial placebo", _md_table(pl.drop(columns="study")), "",
          "Figures: fig1_parallel_trends.png, fig2_event_study_twfe.png, fig3_staggered_cs.png, "
          "fig4_placebo_spatial.png"]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    return tw, cs, pl, es


def run_all(data_dir, out_root, studies=STUDIES, B=499, R=500):
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    all_tw, all_cs, all_pl, summ = [], [], [], []
    grids = {}
    for s in studies:
        if not panel_path(s, data_dir).exists():
            print("missing", s); continue
        print("running", s)
        tw, cs, pl, es = run_study(s, data_dir, out_root, B=B, R=R)
        grids[s] = run_study.last
        all_tw.append(tw); all_cs.append(cs); all_pl.append(pl)
        for y in OUTCOMES:
            for spec, meth in [("S3", "TWFE S3"), ("S4", "TWFE S4 (anticipation)")]:
                r = tw[(tw.outcome == y) & tw.spec.str.startswith(spec)].iloc[0]
                summ.append({"study": s, "outcome": y, "method": meth, "est": r.coef,
                             "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p})
            c = cs[cs.outcome == y].iloc[0]
            summ.append({"study": s, "outcome": y, "method": "Callaway–Sant'Anna",
                         "est": c.att_overall, "ci_low": c.ci_low, "ci_high": c.ci_high,
                         "p": np.nan})
    summ = pd.DataFrame(summ)
    fig_summary(summ, out_root)
    slide_figures(grids, out_root / "slides")
    tw = pd.concat(all_tw); cs = pd.concat(all_cs); pl = pd.concat(all_pl)
    summ.to_csv(out_root / "summary_coefficients.csv", index=False)
    tw.to_csv(out_root / "all_twfe.csv", index=False)
    cs.to_csv(out_root / "all_cs.csv", index=False)
    pl.to_csv(out_root / "all_placebo_spatial.csv", index=False)
    return summ, tw, cs, pl


# ======================================================================================
# combined figures for slides (larger fonts, 2x2 / 1x3 grids)
# ======================================================================================
def _slide_style():
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})


def slide_figures(grids, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    _slide_style()
    order = [s for s in STUDIES if s in grids]
    ref = -1 - ANTICIPATION

    # 1. raw trends 2x2
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True)
    for ax, s in zip(axes.ravel(), order):
        df = grids[s]["df"]
        m = df.groupby(["year", "treated"])[PRIMARY].mean().unstack()
        on = df.loc[df.treated == 1, "onset"]
        ax.axvspan(on.min() - 0.5, on.max() + 0.5, color="#efefef", zorder=0)
        ax.plot(m.index, m[1], color=C_TREAT, lw=2.2, marker="o", ms=4, label="treated")
        ax.plot(m.index, m[0], color=C_CTRL, lw=2.2, marker="o", ms=4, label="control fields")
        ax.set_title(f"{STUDY_LABEL[s]}  (n = {df[df.treated == 1].site_id.nunique()} / "
                     f"{df[df.treated == 0].site_id.nunique()})", loc="left")
        ax.set_ylabel("°C")
    axes[0, 0].legend(loc="upper left")
    fig.text(0.01, 0.005, "Annual mean daytime LST (Landsat 8/9). Grey band = years in which "
             "construction started.", color=INK2, fontsize=10)
    _save(fig, out / "slide_trends_grid.png")

    # 2. event studies 2x2 (TWFE S3)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True)
    for ax, s in zip(axes.ravel(), order):
        es = grids[s]["es"]
        _event_plot(ax, es.event_time, es.coef, es.ci_low, es.ci_high, C_TREAT)
        ax.set_title(STUDY_LABEL[s], loc="left")
        ax.set_ylabel("effect (°C)")
    for ax in axes[1]:
        ax.set_xlabel("years relative to detected construction start")
    fig.text(0.01, 0.005, f"TWFE event study, site FE + city×year FE + weather, 95% CI (SE "
             f"clustered by site). Reference year {ref}; year −1 = anticipation.", color=INK2,
             fontsize=10)
    _save(fig, out / "slide_event_grid.png")

    # 3. placebo 2x2
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for ax, s in zip(axes.ravel(), order):
        g = grids[s]
        lo = min(g["coefs"].min(), 0); hi = max(g["coefs"].max(), g["actual"])
        bins = np.linspace(lo - 0.2, hi + 0.4, 45)
        ax.hist(g["coefs"], bins=bins, color=C_CTRL, alpha=0.85, edgecolor="white", lw=0.6,
                label="placebo draws")
        ax.axvline(g["actual"], color=C_TREAT, lw=3, label="actual effect")
        ax.axvline(0, color=INK2, lw=1)
        pt = "< 0.002" if g["p"] == 0 else f"= {g['p']:.2f}"
        ax.set_title(f"{STUDY_LABEL[s]}: actual {g['actual']:.2f}°C, p {pt}", loc="left")
        ax.set_ylabel("draws")
    axes[0, 0].legend(loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("estimated effect (°C)")
    fig.text(0.01, 0.005, "Spatial placebo: 35% of control fields randomly pseudo-treated with "
             "onsets drawn from real treated sites; spec. S3; 500 draws.", color=INK2,
             fontsize=10)
    _save(fig, out / "slide_placebo_grid.png")

    # 4. Callaway-Sant'Anna for significant studies only
    sig = [s for s in order if grids[s]["cs"]["ci_low"] > 0 or grids[s]["cs"]["ci_high"] < 0]
    if sig:
        fig, axes = plt.subplots(1, len(sig), figsize=(4.4 * len(sig), 4.8), sharey=True,
                                 squeeze=False)
        for ax, s in zip(axes[0], sig):
            ev, c = grids[s]["cs_ev"], grids[s]["cs"]
            _event_plot(ax, ev.event_time, ev.att, ev.ci_low, ev.ci_high, C_ACCENT)
            ax.set_title(f"{STUDY_LABEL[s]}\nATT = {c['att_overall']:.2f}°C "
                         f"[{c['ci_low']:.2f}; {c['ci_high']:.2f}]", loc="left")
            ax.set_xlabel("years relative to start")
        axes[0][0].set_ylabel("ATT (°C)")
        fig.text(0.01, -0.02, "Callaway & Sant'Anna (2021), never-treated controls, outcome net of "
                 "city×year control mean, base year −2, site bootstrap 95% CI.", color=INK2,
                 fontsize=10)
        _save(fig, out / "slide_cs_significant.png")
    plt.rcParams.update({"font.size": 10})
    return sig
