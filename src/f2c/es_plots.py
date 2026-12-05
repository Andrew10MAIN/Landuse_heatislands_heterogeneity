"""Figures for the event-study notebook (results from f2c.event_study).

Every function takes the result dictionaries produced by `event_study.run_models` /
`event_study.run_placebo` plus a key such as 'summer_warehouses_cs', returns the
matplotlib Figure, and saves it when `save=` (path) is given.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from . import event_study as E

# palette (dataviz reference: slot 1 blue, slot 2 orange, slot 3 violet) and text inks
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"twfe": BLUE, "twfe_a": ORANGE, "cs": VIOLET}
C_TREAT, C_CTRL = BLUE, ORANGE
STUDY_COLOR = {"single_family": BLUE, "multi_family": ORANGE, "industry": VIOLET,
               "warehouses": "#1a9e77"}
C_GREY = "#9a9a9a"   # control fields in trend plots

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200})


def _finish(fig, save):
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight", facecolor="white")
    return fig


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _study_data(results, study, outcome):
    for m in E.MODELS:
        k = E.key(outcome, study, m)
        if k in results:
            return results[k].data
    raise KeyError(f"no model for {outcome} / {study} in results")


# --------------------------------------------------------------------------------------
# 1. parallel trends, 2x2 grid of land-use functions
# --------------------------------------------------------------------------------------
def plot_trends_grid(results, outcome="all_year", kind="means", studies=E.STUDIES,
                     colors=None, color_control=C_GREY, show_onset_band=True, save=None):
    """kind='means': annual mean LST of treated sites vs control fields (calendar time);
    kind='gap'  : treated minus same city-year control mean, in event time (±95% CI).
    colors: {study: colour} for treated sites (default = STUDY_COLOR, same as
    plot_event_compare_studies); control fields always `color_control` (grey)."""
    colors = colors or STUDY_COLOR
    studies = [s for s in studies if any(E.key(outcome, s, m) in results for m in E.MODELS)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharex=(kind == "means"))
    for ax, s in zip(axes.ravel(), studies):
        d = _study_data(results, s, outcome)
        nt, nc = d[d.treated == 1].site_id.nunique(), d[d.treated == 0].site_id.nunique()
        color_treated = colors[s]
        if kind == "means":
            m = d.groupby(["year", "treated"])["y"].mean().unstack()
            if show_onset_band:
                on = d.loc[d.treated == 1, "onset"]
                ax.axvspan(on.min() - 0.5, on.max() + 0.5, color="#efefef", zorder=0)
            ax.plot(m.index, m[1], color=color_treated, lw=2.2, marker="o", ms=4, zorder=3,
                    label=f"treated (n={nt})")
            ax.plot(m.index, m[0], color=color_control, lw=2, marker="o", ms=3.5, zorder=2,
                    label=f"control fields (n={nc})")
            ax.set_ylabel("°C")
            ax.legend(loc="best", fontsize=8, frameon=True, framealpha=0.9, edgecolor="none")
        else:
            t = d[d.treated == 1]
            g = t.groupby(t["rel"].clip(E.EVENT_MIN, E.EVENT_MAX))["y_adj"].agg(["mean", "sem"])
            ax.axhline(0, color=INK2, lw=1)
            ax.axvline(-0.5, color=INK2, lw=1, ls="--")
            ax.fill_between(g.index, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"],
                            color=color_treated, alpha=0.15, lw=0)
            ax.plot(g.index, g["mean"], color=color_treated, lw=2, marker="o", ms=4)
            ax.set_ylabel("gap (°C)")
        ax.set_title(f"{E.STUDY_LABEL[s]}  (n = {nt} / {nc})", loc="left")
    for ax in axes.ravel()[len(studies):]:
        ax.set_visible(False)
    xl = "year" if kind == "means" else "years relative to detected construction start (ends pooled)"
    for ax in axes[1]:
        ax.set_xlabel(xl)
    what = ("annual means, treated vs control fields" if kind == "means"
            else "gap treated − controls of the same city and year")
    fig.suptitle(f"{E.OUTCOME_LABEL[outcome]} – {what}", x=0.01, ha="left", fontsize=12)
    if kind == "means" and show_onset_band:
        fig.text(0.01, -0.01, "Grey band = years in which construction started. Landsat 8/9; "
                 "panel balanced as used in the models.", color=INK2, fontsize=9)
    return _finish(fig, save)


# --------------------------------------------------------------------------------------
# 2. event study / staggered effects for one model
# --------------------------------------------------------------------------------------
def _event_axes(ax, ev, color, show_anticipation, show_onset, ci_style, label=None):
    ax.axhline(0, color=INK2, lw=1)
    if show_anticipation:
        ax.axvline(-0.5 - E.ANTICIPATION, color=INK2, lw=1, ls=":")
        ax.axvspan(-0.5 - E.ANTICIPATION, -0.5, color="#f3f0fb", zorder=0)
    if show_onset:
        ax.axvline(-0.5, color=INK2, lw=1, ls="--")
    x = ev["event_time"].to_numpy()
    if ci_style == "band":
        ax.fill_between(x, ev["ci_low"], ev["ci_high"], color=color, alpha=0.18, lw=0)
        ax.plot(x, ev["est"], color=color, lw=2)
    else:
        ax.vlines(x, ev["ci_low"], ev["ci_high"], color=color, lw=2)
    ax.plot(x, ev["est"], "o", color=color, ms=7, mec="white", mew=1.5, label=label)
    ref = ev[ev["is_reference"]]
    ax.plot(ref["event_time"], ref["est"], "o", color="white", mec=color, mew=1.8, ms=7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_event(results, key, color=None, show_anticipation=True, show_onset=True,
               event_range=(E.EVENT_MIN, E.EVENT_MAX), ci_style="bars", show_cohorts=None,
               title=None, save=None):
    """Event-study effects of one model (key e.g. 'summer_warehouses_cs').

    color             : marker / CI colour (default per model)
    show_anticipation : dotted line + shaded anticipation year (−1)
    show_onset        : dashed line at the detected construction start
    event_range       : (min, max) event times shown; None = all
    ci_style          : 'bars' or 'band'
    show_cohorts      : add panel with ATT by cohort (default: True for CS)
    """
    r = results[key]
    color = color or MODEL_COLOR[r.model]
    ev = r.event
    if event_range is not None:
        ev = ev[(ev.event_time >= event_range[0]) & (ev.event_time <= event_range[1])]
    show_cohorts = (r.cohort is not None) if show_cohorts is None else show_cohorts
    if show_cohorts and r.cohort is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
        ax = axes[0]
    else:
        fig, ax = plt.subplots(figsize=(8, 4.4)); axes = [ax]
    _event_axes(ax, ev, color, show_anticipation, show_onset, ci_style)
    ref = r.info.get("reference_event_time")
    ax.set_xlabel(f"years relative to detected construction start (reference = {ref}"
                  + (", year −1 = anticipation)" if show_anticipation else ")"))
    ax.set_ylabel("effect on LST (°C)")
    ci_name = "multiplier-bootstrap 95% CI" if r.model == "cs" else "95% CI, SE clustered by site"
    ax.set_title(f"A. {E.MODEL_LABEL[r.model]}: effect by event time, {ci_name}\n"
                 f"overall effect (e ≥ 0) = {r.est:.2f}°C [{r.ci_low:.2f}; {r.ci_high:.2f}], "
                 f"p {_fmt_p(r.p)}", loc="left", fontsize=10)
    if len(axes) > 1:
        c = r.cohort
        ax = axes[1]
        ax.axhline(0, color=INK2, lw=1)
        lab = [f"{int(g)}\nn={int(n)}" for g, n in zip(c.cohort, c.n_sites)]
        ax.set_axisbelow(True)
        ax.bar(lab, c.est, color=color, width=0.6, zorder=2)
        ax.vlines(lab, c.ci_low, c.ci_high, color=INK, lw=1.2, zorder=3)
        ax.set_xlabel("cohort (construction start year), n = sites")
        ax.set_ylabel("ATT (°C)")
        ax.set_title("B. ATT by cohort (average over e ≥ 0)", loc="left", fontsize=10)
    fig.suptitle(title or f"{E.STUDY_LABEL[r.study]} – {E.OUTCOME_LABEL[r.outcome]}",
                 x=0.01, ha="left", fontsize=12)
    return _finish(fig, save)


def plot_event_compare(results, outcome, study, models=E.MODELS, colors=None,
                       event_range=(E.EVENT_MIN, E.EVENT_MAX), show_anticipation=True,
                       save=None):
    """All models of one study/outcome on one axis (slightly offset)."""
    colors = colors or MODEL_COLOR
    fig, ax = plt.subplots(figsize=(9, 4.6))
    offs = np.linspace(-0.2, 0.2, len(models))
    for off, m in zip(offs, models):
        r = results[E.key(outcome, study, m)]
        ev = r.event
        if event_range is not None:
            ev = ev[(ev.event_time >= event_range[0]) & (ev.event_time <= event_range[1])]
        ev = ev.assign(event_time=ev.event_time + off)
        _event_axes(ax, ev, colors[m], show_anticipation and m == models[0], m == models[0],
                    "bars", label=f"{E.MODEL_LABEL[m]}: {r.est:.2f}°C")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlabel("years relative to detected construction start")
    ax.set_ylabel("effect on LST (°C)")
    ax.set_title(f"{E.STUDY_LABEL[study]} – {E.OUTCOME_LABEL[outcome]}", loc="left")
    return _finish(fig, save)


# --------------------------------------------------------------------------------------
# 3. placebo
# --------------------------------------------------------------------------------------
def plot_placebo(placebo, key, color_draws=C_CTRL, color_actual=VIOLET, bins=40, ax=None,
                 save=None):
    """Randomisation distribution of CS placebo effects vs the actual effect."""
    pr = placebo[key]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 4.4))
    else:
        fig = ax.figure
    dr = pr.draws[np.isfinite(pr.draws)]
    lo, hi = min(dr.min(), 0, pr.actual), max(dr.max(), 0, pr.actual)
    ax.set_axisbelow(True)
    ax.hist(dr, bins=np.linspace(lo - 0.2, hi + 0.4, bins), color=color_draws, alpha=0.85,
            edgecolor="white", lw=0.6, label="placebo draws")
    ax.axvline(pr.actual, color=color_actual, lw=3, label="actual effect")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("estimated effect (°C)")
    ax.set_ylabel("draws")
    ax.set_title(f"{E.STUDY_LABEL[pr.study]}: actual {pr.actual:.2f}°C, "
                 f"randomisation p {_fmt_p(pr.p) if pr.p > 0 else f'< {1 / len(dr):.3f}'}",
                 loc="left", fontsize=10)
    if own:
        ax.legend(loc="upper right", fontsize=8)
        fig.suptitle(f"Spatial placebo (CS) – {E.OUTCOME_LABEL[pr.outcome]}\n"
                     f"{pr.n_fake} of {pr.n_controls} control fields pseudo-treated, "
                     f"{len(dr)} draws", x=0.01, ha="left", fontsize=11)
        return _finish(fig, save)
    return fig


def plot_placebo_grid(placebo, outcome="all_year", model="cs", studies=E.STUDIES, save=None,
                      **kw):
    ks = [E.key(outcome, s, model) for s in studies if E.key(outcome, s, model) in placebo]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4))
    for ax, k in zip(axes.ravel(), ks):
        plot_placebo(placebo, k, ax=ax, **kw)
    for ax in axes.ravel()[len(ks):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    pr = placebo[ks[0]]
    fig.suptitle(f"Spatial placebo, Callaway–Sant'Anna – {E.OUTCOME_LABEL[outcome]}",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.01, f"{int(pr.info['share'] * 100)}% of control fields randomly "
             "pseudo-treated with onsets drawn from real treated sites; "
             f"{len(pr.draws)} draws each.", color=INK2, fontsize=9)
    return _finish(fig, save)


# --------------------------------------------------------------------------------------
# 4. summary of coefficients (all studies x models x outcomes)
# --------------------------------------------------------------------------------------
def plot_summary(results, models=E.MODELS, outcomes=tuple(E.OUTCOMES), studies=E.STUDIES,
                 colors=None, legend_loc=None, save=None):
    import textwrap
    colors = colors or MODEL_COLOR
    outcomes = list(outcomes)
    studies = [s for s in studies if any(E.key(o, s, m) in results
                                         for o in outcomes for m in models)]
    fig, axes = plt.subplots(1, len(outcomes), figsize=(max(6.2 * len(outcomes), 9), 4.9),
                             sharey=True, squeeze=False)
    offs = np.linspace(-0.22, 0.22, len(models))   # last model (CS) on top in each group
    for ax, o in zip(axes[0], outcomes):
        for off, m in zip(offs, models):
            rs = [results.get(E.key(o, s, m)) for s in studies]
            pos = np.arange(len(studies)) + off
            for p_, r in zip(pos, rs):
                if r is None:
                    continue
                ax.hlines(p_, r.ci_low, r.ci_high, color=colors[m], lw=2)
                ax.plot(r.est, p_, "o", color=colors[m], ms=7, mec="white", mew=1.5)
                ax.text(r.ci_high + 0.08, p_, f"{r.est:.2f}", ha="left", va="center",
                        fontsize=7.5, color=INK)
            ax.plot([], [], "o", color=colors[m], label=E.MODEL_LABEL[m])
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(np.arange(len(studies)))
        ax.set_yticklabels([E.STUDY_LABEL[s] for s in studies])
        ax.set_xlabel("effect of field → built-up (°C), 95% CI")
        ax.set_title(E.OUTCOME_LABEL[o], loc="left", fontsize=10)
    axes[0][0].set_ylim(-0.6, len(studies) - 0.4)   # first study at the bottom (as in fig0)
    legend_loc = legend_loc or "lower right"
    axes[0][0].legend(loc=legend_loc, fontsize=8, frameon=True, framealpha=0.9,
                      edgecolor="none")
    fig.suptitle("Effect of converting fields to built-up land on daytime land surface "
                 "temperature", x=0.01, ha="left", fontsize=12)
    note = ("All models with weather controls (ERA5-Land). TWFE: site FE + city×year FE, SE "
            "clustered by site. CS: diff-diff, never-treated controls, 1-year anticipation, "
            "multiplier bootstrap; effect = average over e ≥ 0.")
    fig.text(0.01, -0.01, textwrap.fill(note, 115 if len(outcomes) == 1 else 185),
             color=INK2, fontsize=8.5, va="top")
    return _finish(fig, save)



def plot_event_compare_studies(results, outcome="summer", model="cs", studies=E.STUDIES,
                               colors=None, event_range=(E.EVENT_MIN, E.EVENT_MAX),
                               show_anticipation=True, show_onset=True, ci_style="bars",
                               title=None, save=None):
    """One model (default CS) for all land-use functions on one axis (slightly offset)."""
    colors = colors or STUDY_COLOR
    studies = [s for s in studies if E.key(outcome, s, model) in results]
    fig, ax = plt.subplots(figsize=(10, 5))
    offs = np.linspace(-0.24, 0.24, len(studies))
    for i, (off, s) in enumerate(zip(offs, studies)):
        r = results[E.key(outcome, s, model)]
        ev = r.event
        if event_range is not None:
            ev = ev[(ev.event_time >= event_range[0]) & (ev.event_time <= event_range[1])]
        ev = ev.assign(event_time=ev.event_time + off)
        _event_axes(ax, ev, colors[s], show_anticipation and i == 0, show_onset and i == 0,
                    ci_style, label=f"{E.STUDY_LABEL[s]}: {r.est:.2f}°C "
                                    f"[{r.ci_low:.2f}; {r.ci_high:.2f}]")
    ax.legend(loc="upper left", fontsize=9)
    ref = results[E.key(outcome, studies[0], model)].info.get("reference_event_time")
    ax.set_xlabel(f"years relative to detected construction start (reference = {ref}"
                  + (", year −1 = anticipation)" if show_anticipation else ")"))
    ax.set_ylabel("effect on LST (°C)")
    ax.set_title(title or f"{E.MODEL_LABEL[model]} by land-use function – "
                 f"{E.OUTCOME_LABEL[outcome]}", loc="left")
    return _finish(fig, save)
