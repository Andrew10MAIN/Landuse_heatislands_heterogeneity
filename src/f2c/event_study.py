"""Event-study DiD for field -> built-up conversion (4 land-use functions x 2 LST outcomes).

Models (all with ERA5-Land weather controls):
  twfe    TWFE:  Y ~ D + weather + site FE + city x year FE          (= old spec S3)
                 D = 1 from the detected construction start (event time e >= 0)
  twfe_a  TWFE with 1-year anticipation: D = 1 from e >= -1           (= old spec S4)
  cs      Callaway & Sant'Anna (2021) via the `diff-diff` package (main model):
            never-treated controls, anticipation = 1 (base year g-2), universal base period,
            outcome net of the city x year mean of control sites (controls compared within
            city, like city x year FE), weather as covariates (outcome-regression),
            SE clustered by site, multiplier bootstrap.

Headline CS effect (`att_post`) = group-size weighted ATT(g,t) over e >= 0, i.e. the same
estimand as the TWFE "D from onset" coefficient. diff-diff's own `att` also averages the
anticipation year (e >= -1) and is kept as `att_incl_anticipation`.

Result dictionaries are keyed  '<outcome>_<study>_<model>', e.g.
  'summer_warehouses_cs', 'all_year_industry_twfe_a'
with outcome in {'all_year' (lst_day_mean), 'summer' (lst_day_jja, Jun-Aug)}.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

try:
    import diff_diff
    from diff_diff import CallawaySantAnna
except ImportError as e:  # pragma: no cover
    raise ImportError('pip install "diff-diff>=4.1"   (Callaway–Sant\'Anna estimator)') from e
if int(diff_diff.__version__.split(".")[0]) < 4:   # results.aggregate() / event-study vcov
    raise ImportError(f"diff-diff {diff_diff.__version__} is too old: run  "
                      'pip install -U "diff-diff>=4.1"  and restart the kernel')

# --------------------------------------------------------------------------------------
# design constants
# --------------------------------------------------------------------------------------
STUDIES = ["single_family", "multi_family", "industry", "warehouses"]
STUDY_LABEL = {"single_family": "Single-family housing", "multi_family": "Multi-family housing",
               "industry": "Industry", "warehouses": "Warehouses"}
LEGACY_FILES = {"single_family": "mieszkaniowka_jednorodzinna",
                "multi_family": "mieszkaniowka_wielorodzinna",
                "industry": "przemysl", "warehouses": "magazyny"}
OUTCOMES = {"all_year": "lst_day_mean", "summer": "lst_day_jja"}
OUTCOME_LABEL = {"all_year": "Daytime LST – annual mean (°C)",
                 "summer": "Daytime LST – summer, Jun–Aug (°C)"}
MODELS = ["twfe", "twfe_a", "cs"]
MODEL_LABEL = {"twfe": "TWFE", "twfe_a": "TWFE (anticipation)", "cs": "Callaway–Sant'Anna"}
WEATHER = ["precip_mm", "t2m_c", "wind_ms", "soil_moist", "solar_mj_m2"]
ANTICIPATION = 1          # Dynamic World detects construction ~1 year late -> year -1 partly treated
EVENT_MIN, EVENT_MAX = -6, 6   # TWFE event-study bins (ends pooled)
MAX_GAP = 3               # sites with <= MAX_GAP missing years are interpolated, others dropped


def key(outcome: str, study: str, model: str) -> str:
    return f"{outcome}_{study}_{model}"


def parse_key(k: str) -> tuple[str, str, str]:
    """'summer_multi_family_twfe_a' -> ('summer', 'multi_family', 'twfe_a')."""
    outcome = next(o for o in OUTCOMES if k.startswith(o + "_"))
    rest = k[len(outcome) + 1:]
    model = next(m for m in sorted(MODELS, key=len, reverse=True) if rest.endswith("_" + m))
    return outcome, rest[: -len(model) - 1], model


# --------------------------------------------------------------------------------------
# result containers
# --------------------------------------------------------------------------------------
@dataclass
class ModelResult:
    """Everything about one fitted model. `raw` = the underlying fitted object
    (statsmodels RegressionResults for TWFE, diff-diff CallawaySantAnnaResults for CS)."""
    key: str
    study: str
    outcome: str
    model: str
    est: float
    se: float
    ci_low: float
    ci_high: float
    p: float
    event: pd.DataFrame                    # event_time, est, se, ci_low, ci_high, p, is_reference
    raw: Any
    raw_event: Any = None                  # TWFE event-study regression / CS EventStudyResults
    cohort: pd.DataFrame | None = None     # CS only: ATT by cohort
    data: pd.DataFrame | None = field(default=None, repr=False)
    info: dict = field(default_factory=dict)

    def summary(self) -> pd.Series:
        return pd.Series({"key": self.key, "study": self.study, "outcome": self.outcome,
                          "model": self.model, "est": self.est, "se": self.se,
                          "ci_low": self.ci_low, "ci_high": self.ci_high, "p": self.p, **self.info})


@dataclass
class PlaceboResult:
    key: str
    study: str
    outcome: str
    model: str
    actual: float
    draws: np.ndarray
    p: float                 # share of |placebo| >= |actual|
    n_fake: int
    n_controls: int
    info: dict = field(default_factory=dict)

    def summary(self) -> pd.Series:
        return pd.Series({"key": self.key, "study": self.study, "outcome": self.outcome,
                          "actual": self.actual, "placebo_mean": np.nanmean(self.draws),
                          "placebo_sd": np.nanstd(self.draws, ddof=1),
                          "placebo_p95_abs": np.nanpercentile(np.abs(self.draws), 95),
                          "p_randomization": self.p, "n_fake_treated": self.n_fake,
                          "n_control_sites": self.n_controls, "R": int(np.isfinite(self.draws).sum())})


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def panel_path(study, data_dir) -> Path:
    p = Path(data_dir) / f"panel_{study}.parquet"
    if not p.exists() and study in LEGACY_FILES:
        p = Path(data_dir) / f"panel_{LEGACY_FILES[study]}.parquet"
    return p


def load_panel(study, data_dir) -> pd.DataFrame:
    df = pd.read_parquet(panel_path(study, data_dir))
    df["onset"] = df["onset"].where(df["treated"] == 1)
    return df


def prepare(df: pd.DataFrame, y: str, weather=WEATHER, max_gap=MAX_GAP, verbose=True):
    """Balanced panel for one outcome + model variables.

    Missing site-years (mostly cloudy summers 2016-17 for JJA) are linearly interpolated
    within a site when the site misses <= max_gap years; sites with more gaps are dropped.
    Adds: y (outcome), y_adj (y minus city x year mean of controls), first_treat
    (0 = never treated), D, D_ant, rel, city_year, interpolated (flag).
    """
    cols = [y] + list(weather)
    d = df.sort_values(["site_id", "year"]).copy()
    n_miss = d[cols].isna().any(axis=1).groupby(d["site_id"]).sum()
    drop = n_miss[n_miss > max_gap].index
    d = d[~d["site_id"].isin(drop)].copy()
    d["interpolated"] = d[cols].isna().any(axis=1)
    d[cols] = (d.groupby("site_id")[cols]
                .transform(lambda s: s.interpolate(limit_direction="both")))
    d = d.dropna(subset=cols)
    d["y"] = d[y].astype(float)
    cm = d[d.treated == 0].groupby(["city", "year"])["y"].mean().rename("_cm")
    d = d.join(cm, on=["city", "year"])
    d = d.dropna(subset=["_cm"])
    d["y_adj"] = d["y"] - d.pop("_cm")
    d["first_treat"] = np.where(d.treated == 1, d["onset"], 0).astype(int)
    d["D"] = ((d.treated == 1) & (d.year >= d.onset)).astype(int)
    d["D_ant"] = ((d.treated == 1) & (d.year >= d.onset - ANTICIPATION)).astype(int)
    d["rel"] = np.where(d.treated == 1, d.year - d.onset, np.nan)
    d["city_year"] = d["city"].astype(str) + "_" + d["year"].astype(str)
    info = {"n_treated": int(d.loc[d.treated == 1, "site_id"].nunique()),
            "n_controls": int(d.loc[d.treated == 0, "site_id"].nunique()),
            "n_dropped_sites": int(len(drop)),
            "n_interpolated_obs": int(d["interpolated"].sum())}
    if verbose:
        print(f"  {y}: treated {info['n_treated']}, controls {info['n_controls']}, "
              f"dropped {info['n_dropped_sites']} sites (> {max_gap} missing yrs), "
              f"interpolated {info['n_interpolated_obs']} site-years")
    d.attrs["prep_info"] = info
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# TWFE
# --------------------------------------------------------------------------------------
def _ols_fe(d, y, x_cols, fe_cols=("site_id", "city_year"), cluster="site_id"):
    X = d[x_cols].astype(float)
    for fe in fe_cols:
        X = X.join(pd.get_dummies(d[fe], prefix=fe, drop_first=True, dtype=float))
    X = sm.add_constant(X, has_constant="add")
    groups = pd.factorize(d[cluster])[0]
    with warnings.catch_warnings():
        # weather is nearly collinear with city x year FE (ERA5 ~9 km grid) -> rank warnings;
        # the treatment coefficient is identified and unaffected
        warnings.simplefilter("ignore")
        return sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": groups})


def _twfe_event(d, weather, anticipation):
    ref = -1 - anticipation
    rel = d["rel"].clip(EVENT_MIN, EVENT_MAX)
    d = d.copy()
    cols = []
    for k in range(EVENT_MIN, EVENT_MAX + 1):
        if k == ref:
            continue
        c = f"ev_{k}".replace("-", "m")
        d[c] = ((d.treated == 1) & (rel == k)).astype(int)
        cols.append((k, c))
    res = _ols_fe(d, "y", [c for _, c in cols] + list(weather))
    ci = res.conf_int()
    ev = pd.DataFrame({"event_time": [k for k, _ in cols],
                       "est": [res.params[c] for _, c in cols],
                       "se": [res.bse[c] for _, c in cols],
                       "ci_low": [ci.loc[c, 0] for _, c in cols],
                       "ci_high": [ci.loc[c, 1] for _, c in cols],
                       "p": [res.pvalues[c] for _, c in cols], "is_reference": False})
    ev = pd.concat([ev, pd.DataFrame([{"event_time": ref, "est": 0.0, "se": np.nan,
                                       "ci_low": 0.0, "ci_high": 0.0, "p": np.nan,
                                       "is_reference": True}])])
    return ev.sort_values("event_time").reset_index(drop=True), res


def fit_twfe(d, study, outcome, anticipation=False, weather=WEATHER) -> ModelResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # NaN SE of collinear weather/FE columns (not used)
        return _fit_twfe(d, study, outcome, anticipation, weather)


def _fit_twfe(d, study, outcome, anticipation, weather) -> ModelResult:
    model = "twfe_a" if anticipation else "twfe"
    x = "D_ant" if anticipation else "D"
    res = _ols_fe(d, "y", [x] + list(weather))
    ci = res.conf_int().loc[x]
    ev, res_ev = _twfe_event(d, weather, ANTICIPATION if anticipation else 0)
    return ModelResult(key(outcome, study, model), study, outcome, model,
                       est=res.params[x], se=res.bse[x], ci_low=ci[0], ci_high=ci[1],
                       p=res.pvalues[x], event=ev, raw=res, raw_event=res_ev, data=d,
                       info={**d.attrs.get("prep_info", {}), "n_obs": int(res.nobs),
                             "reference_event_time": -1 - (ANTICIPATION if anticipation else 0),
                             "anticipation": ANTICIPATION if anticipation else 0})


# --------------------------------------------------------------------------------------
# Callaway & Sant'Anna (diff-diff)
# --------------------------------------------------------------------------------------
def _cs_estimator(n_bootstrap, seed, method="reg"):
    return CallawaySantAnna(control_group="never_treated", anticipation=ANTICIPATION,
                            base_period="universal", estimation_method=method,
                            cluster="site_id", n_bootstrap=n_bootstrap,
                            bootstrap_weights="rademacher", seed=seed)


def _att_post(res, d):
    """Group-size weighted ATT(g,t) over e >= 0 (+ SE from the event-study vcov)."""
    es = res.aggregate("event_study")
    e = es.to_dataframe()
    sizes = d[d.treated == 1].groupby("first_treat")["site_id"].nunique()
    # number of treated units observed at each event time
    gt = res.to_dataframe()
    gt = gt[np.isfinite(gt["effect"])]
    gt["e"] = gt["time"] - gt["group"]
    n_e = gt[gt.e >= 0].groupby("e")["group"].apply(lambda g: sizes.reindex(g).sum())
    idx = list(np.asarray(es.vcov_index))
    post = [k for k in n_e.index if k in idx]
    w = n_e.loc[post].to_numpy(float); w /= w.sum()
    att = float(np.dot(w, e.set_index("event_time").loc[post, "att"].to_numpy()))
    V = np.asarray(es.vcov)
    sel = [idx.index(k) for k in post]
    se = float(np.sqrt(w @ V[np.ix_(sel, sel)] @ w))
    return att, se, es


def _cohort_post(res):
    """ATT by cohort averaged over e >= 0 only (consistent with `att_post`).
    diff-diff's 'group' aggregation also averages the anticipation year (e = -1); we
    re-aggregate on a copy of the fit with the aggregation window set to t >= g
    (point estimates and replayed bootstrap inference; the fit itself is unchanged)."""
    import copy
    kit = getattr(res, "_aggregation_kit", None)
    if kit is None or not hasattr(kit, "anticipation"):
        warnings.warn("diff-diff internals changed: cohort ATT includes the anticipation year")
        return res.aggregate("group").to_dataframe()
    r2, k2 = copy.copy(res), copy.copy(kit)
    k2.anticipation = 0
    r2._aggregation_kit = k2
    return r2.aggregate("group").to_dataframe()


def fit_cs(d, study, outcome, weather=WEATHER, n_bootstrap=999, seed=42, method="reg",
           alpha=0.05) -> ModelResult:
    cs = _cs_estimator(n_bootstrap, seed, method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # NaN SE for the reference cells (base year) is expected
        res = cs.fit(d, outcome="y_adj", unit="site_id", time="year", first_treat="first_treat",
                     covariates=list(weather) if weather else None)
        att, se, es = _att_post(res, d)
        coh = _cohort_post(res)
    z = stats.norm.ppf(1 - alpha / 2)
    p = float(2 * (1 - stats.norm.cdf(abs(att / se))))
    e = es.to_dataframe().rename(columns={"att": "est", "conf_int_lower": "ci_low",
                                          "conf_int_upper": "ci_high", "p_value": "p"})
    e["is_reference"] = e["is_reference"].fillna(False).astype(bool)
    e.loc[e.is_reference, ["est", "ci_low", "ci_high"]] = 0.0
    sizes = d[d.treated == 1].groupby("first_treat")["site_id"].nunique()
    cohort = pd.DataFrame({"cohort": coh["label"].astype(int), "est": coh["att"],
                           "se": coh["se"], "ci_low": coh["conf_int_lower"],
                           "ci_high": coh["conf_int_upper"], "p": coh["p_value"]})
    cohort["n_sites"] = cohort["cohort"].map(sizes).astype(int)
    return ModelResult(key(outcome, study, "cs"), study, outcome, "cs",
                       est=att, se=se, ci_low=att - z * se, ci_high=att + z * se, p=p,
                       event=e[["event_time", "est", "se", "ci_low", "ci_high", "p",
                                "is_reference"]].sort_values("event_time").reset_index(drop=True),
                       raw=res, raw_event=es, cohort=cohort, data=d,
                       info={**d.attrs.get("prep_info", {}), "n_obs": int(res.n_obs),
                             "att_incl_anticipation": float(res.att),
                             "se_incl_anticipation": float(res.se),
                             "p_incl_anticipation": float(res.p_value),
                             "reference_event_time": -1 - ANTICIPATION,
                             "anticipation": ANTICIPATION, "n_bootstrap": n_bootstrap,
                             "estimation_method": method,
                             "covariates": list(weather) if weather else None})


# --------------------------------------------------------------------------------------
# runners
# --------------------------------------------------------------------------------------
def run_models(data_dir, studies=STUDIES, outcomes=tuple(OUTCOMES), models=MODELS,
               weather=WEATHER, cs_weather="same", n_bootstrap=999, seed=42,
               verbose=True) -> dict[str, ModelResult]:
    """Fit all model x outcome x study combinations -> {key: ModelResult}.
    cs_weather: covariates for CS ('same' = `weather`; None = CS without covariates)."""
    cs_weather = weather if (isinstance(cs_weather, str) and cs_weather == "same") else cs_weather
    out = {}
    for study in studies:
        if not panel_path(study, data_dir).exists():
            print("missing panel:", study); continue
        raw = load_panel(study, data_dir)
        if verbose:
            print(study)
        for outcome in outcomes:
            d = prepare(raw, OUTCOMES[outcome], weather, verbose=verbose)
            for m in models:
                if m == "twfe":
                    r = fit_twfe(d, study, outcome, False, weather)
                elif m == "twfe_a":
                    r = fit_twfe(d, study, outcome, True, weather)
                elif m == "cs":
                    r = fit_cs(d, study, outcome, cs_weather, n_bootstrap, seed)
                else:
                    raise ValueError(m)
                out[r.key] = r
    return out


def summary_table(results: dict) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results.values()]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# spatial placebo for CS
# --------------------------------------------------------------------------------------
def _cs_point(d, weather, method):
    """Fast CS point estimate (no inference) of att_post for placebo draws."""
    cs = _cs_estimator(0, None, method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cs.fit(d, outcome="y_adj", unit="site_id", time="year", first_treat="first_treat",
                     covariates=list(weather) if weather else None)
    gt = res.to_dataframe()
    gt = gt[np.isfinite(gt["effect"])]
    gt = gt[gt["time"] >= gt["group"]]
    if gt.empty:
        return np.nan
    sizes = d[d.treated == 1].groupby("first_treat")["site_id"].nunique()
    return float(np.average(gt["effect"], weights=gt["group"].map(sizes)))


def placebo_cs(result: ModelResult, R=500, share=0.35, seed=7, weather=WEATHER,
               method="reg", progress=False) -> PlaceboResult:
    """Only control fields; `share` of them pseudo-treated with onsets drawn from the real
    treated onsets; y_adj recomputed against the remaining controls; CS refitted R times."""
    d0 = result.data
    ctrl = d0[d0.treated == 0].copy()
    sites = ctrl["site_id"].unique()
    onsets = d0.loc[d0.treated == 1].drop_duplicates("site_id")["onset"].to_numpy()
    n_fake = max(2, int(round(share * len(sites))))
    rng = np.random.default_rng(seed)
    draws = np.full(R, np.nan)
    for i in range(R):
        fake = rng.choice(sites, n_fake, replace=False)
        fon = dict(zip(fake, rng.choice(onsets, n_fake, replace=True)))
        d = ctrl.copy()
        d["treated"] = d["site_id"].isin(fake).astype(int)
        d["onset"] = d["site_id"].map(fon)
        cm = d[d.treated == 0].groupby(["city", "year"])["y"].mean().rename("_cm")
        d = d.drop(columns="y_adj").join(cm, on=["city", "year"]).dropna(subset=["_cm"])
        d["y_adj"] = d["y"] - d.pop("_cm")
        d["first_treat"] = np.where(d.treated == 1, d["onset"], 0).astype(int)
        try:
            draws[i] = _cs_point(d, weather, method)
        except Exception:      # degenerate draw (e.g. a city without controls)
            pass
        if progress and (i + 1) % 50 == 0:
            print(f"    {result.key}: {i + 1}/{R}")
    ok = draws[np.isfinite(draws)]
    p = float(np.mean(np.abs(ok) >= abs(result.est))) if len(ok) else np.nan
    return PlaceboResult(result.key, result.study, result.outcome, result.model,
                         actual=result.est, draws=draws, p=p, n_fake=n_fake,
                         n_controls=len(sites), info={"share": share, "seed": seed})


def run_placebo(results: dict, keys=None, R=500, share=0.35, seed=7, weather="same",
                progress=True) -> dict[str, PlaceboResult]:
    """Placebo for CS models (default: every '*_cs' key in `results`).
    weather='same' uses the covariates of the fitted CS model."""
    keys = keys or [k for k in results if k.endswith("_cs")]
    out = {}
    for k in keys:
        if progress:
            print("placebo", k)
        w = results[k].info.get("covariates") if weather == "same" else weather
        out[k] = placebo_cs(results[k], R=R, share=share, seed=seed, weather=w,
                            progress=False)
    return out


def placebo_table(placebo: dict) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in placebo.values()]).reset_index(drop=True)
