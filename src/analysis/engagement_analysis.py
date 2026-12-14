"""
Watch behaviour (EDA section 3) and engagement (EDA section 4) analysis.

Principles
    * watch_ratio values above 1 are NEVER removed or capped: they can be genuine replays.
    * Distributions of the full 11.5M rows are computed with np.histogram / groupby; only
      scatter-type plots and rank correlations use a reproducible random sample.
    * Repeat-viewing analysis uses a sorted 1-D (user, video) key, not a user-item matrix.

Run on its own from the project root:   python src/analysis/engagement_analysis.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import eda_common as C
from video_analysis import MIN_INTERACTIONS_FOR_RANKING, build_video_summary

log = logging.getLogger("eda.engagement")

NEAR_ONE_TOL = 0.01                  # |watch_ratio - 1| <= tol counts as "equal to 1"
EXTREME_THRESHOLDS = (2, 5, 10, 100)
EXTREME_FLAG = 10                    # profile rows above this ratio
N_BINS = 10
TOP_N = 20
SHRINKAGE_PRIOR_STRENGTH = 50  # prior interaction-equivalents for stabilising video engagement


# --------------------------------------------------------------------------- #
# Section 3: watch behaviour
# --------------------------------------------------------------------------- #

def run_watch_behaviour(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()
    n = len(df)
    wr = df["watch_ratio"].to_numpy()                      # zero-copy view; never modified

    # Descriptive statistics on the FULL data
    stats = {c: C.series_summary(df[c]) for c in ("watch_ratio", "play_duration", "video_duration")}
    C.save_table(ctx, pd.DataFrame(stats).T.reset_index().rename(columns={"index": "column"}), "descriptive_stats")

    # Below / equal / above 1
    below = int((wr < 1 - NEAR_ONE_TOL).sum())
    near = int(((wr >= 1 - NEAR_ONE_TOL) & (wr <= 1 + NEAR_ONE_TOL)).sum())
    above = int((wr > 1 + NEAR_ONE_TOL).sum())
    exact1 = int((wr == 1.0).sum())
    zero = int((wr == 0).sum())
    cat = pd.DataFrame({
        "category": [f"below 1 (< {1 - NEAR_ONE_TOL:g})", f"about 1 (|r-1| <= {NEAR_ONE_TOL:g})",
                     f"above 1 (> {1 + NEAR_ONE_TOL:g})"],
        "rows": [below, near, above]})
    cat["pct_rows"] = 100.0 * cat["rows"] / n
    C.save_table(ctx, cat, "watch_ratio_categories")
    categories = {"tolerance": NEAR_ONE_TOL, "below_1": below, "near_1": near, "above_1": above,
                  "exactly_1": exact1, "zero": zero, "pct_below_1": 100.0 * below / n,
                  "pct_near_1": 100.0 * near / n, "pct_above_1": 100.0 * above / n,
                  "pct_strictly_above_1": 100.0 * float((wr > 1).mean())}

    # Extreme values (flagged and profiled, never removed)
    thr = {str(t): {"count": int((wr > t).sum()), "pct": 100.0 * float((wr > t).mean())} for t in EXTREME_THRESHOLDS}
    k = min(100, n)
    top_idx = np.argpartition(wr, -k)[-k:]
    top = df.iloc[top_idx].sort_values("watch_ratio", ascending=False)
    C.save_table(ctx, top, "extreme_watch_ratio_top100")

    ext = df.loc[df["watch_ratio"] > EXTREME_FLAG, ["user_id", "video_id", "play_duration", "video_duration", "watch_ratio"]]
    vd_p10 = float(df["video_duration"].quantile(0.10))
    profile = {"threshold": EXTREME_FLAG, "rows": int(len(ext))}
    if len(ext):
        top_vid = ext["video_id"].value_counts()
        top_usr = ext["user_id"].value_counts()
        profile.update({
            "users": int(ext["user_id"].nunique()), "videos": int(ext["video_id"].nunique()),
            "median_video_duration": float(ext["video_duration"].median()),
            "overall_median_video_duration": float(df["video_duration"].median()),
            "median_play_duration": float(ext["play_duration"].median()),
            "overall_median_play_duration": float(df["play_duration"].median()),
            "pct_with_video_duration_in_bottom_10pct": 100.0 * float((ext["video_duration"] <= vd_p10).mean()),
            "top10_videos_share_of_extremes_pct": 100.0 * float(top_vid.head(10).sum() / len(ext)),
            "top10_users_share_of_extremes_pct": 100.0 * float(top_usr.head(10).sum() / len(ext)),
        })
        C.save_table(ctx, top_vid.head(TOP_N).rename_axis("video_id").reset_index(name="extreme_rows"),
                     "extreme_watch_ratio_videos")

    # Relationship between play and video duration (sample: pairwise rank correlation + hexbin)
    s = ctx.sample(df)
    pv = {
        "sample_size": int(len(s)),
        "pearson": float(s["play_duration"].corr(s["video_duration"])),
        "spearman": C.spearman(s["play_duration"], s["video_duration"]),
        "share_play_exceeds_video_pct": 100.0 * float((df["play_duration"] > df["video_duration"]).mean()),
        "share_play_below_half_video_pct": 100.0 * float((df["play_duration"] < 0.5 * df["video_duration"]).mean()),
    }

    findings = {"n_rows": n, "stats": stats, "categories": categories,
                "extreme": {"thresholds": thr, "profile": profile}, "play_vs_video": pv}
    _plot_watch(ctx, df, s, wr, categories, thr, ext, findings)
    return findings


def _plot_watch(ctx, df, s, wr, categories, thr, ext, F) -> None:
    stats = F["stats"]

    # watch_ratio distribution (computed on ALL rows via np.histogram)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    edges = np.linspace(0, 5, 101)
    cnt, _ = np.histogram(wr, bins=edges)
    axes[0].bar(edges[:-1], cnt, width=np.diff(edges), align="edge", color="#4C72B0")
    axes[0].axvline(1.0, color="crimson", ls="--", label="watch ratio = 1")
    n_above5 = int((wr > 5).sum())
    axes[0].set(title="Watch ratio distribution (0 to 5)", xlabel="watch_ratio", ylabel="Number of interactions")
    axes[0].text(0.97, 0.95, f"{n_above5:,} rows > 5 not shown", transform=axes[0].transAxes, ha="right", va="top",
                 fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    axes[0].legend(loc="center right")
    pos = wr[wr > 0]
    if len(pos) > 1 and pos.max() > pos.min():
        ledges = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 80)
        lcnt, _ = np.histogram(pos, bins=ledges)
        axes[1].bar(ledges[:-1], lcnt, width=np.diff(ledges), align="edge", color="#55A868")
        axes[1].set_xscale("log")
        axes[1].axvline(1.0, color="crimson", ls="--")
    axes[1].set(title="Watch ratio distribution, full range (log x-axis)", xlabel="watch_ratio (log scale, > 0 only)",
                ylabel="Number of interactions")
    C.save_fig(ctx, fig, "watch_ratio_distribution")

    # below / about / above 1
    fig, ax = plt.subplots(figsize=(7, 4.8))
    labels = ["below 1", "about 1", "above 1"]
    vals = [categories["pct_below_1"], categories["pct_near_1"], categories["pct_above_1"]]
    bars = ax.bar(labels, vals, color=["#4C72B0", "#8C8C8C", "#DD8452"])
    ax.bar_label(bars, fmt="%.2f%%", padding=2)
    ax.set(title="Share of interactions by watch ratio category", xlabel=f"Category (about 1 means |r-1| <= {NEAR_ONE_TOL:g})",
           ylabel="% of interactions")
    C.save_fig(ctx, fig, "watch_ratio_categories")

    # play_duration and video_duration distributions (full data)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for row, col in enumerate(("play_duration", "video_duration")):
        x = df[col].to_numpy()
        hi = float(np.quantile(x, 0.99))
        e = np.linspace(float(x.min()), hi, 100)
        c, _ = np.histogram(x, bins=e)
        axes[row, 0].bar(e[:-1], c, width=np.diff(e), align="edge", color="#4C72B0")
        axes[row, 0].set(title=f"{col} (up to 99th percentile)", xlabel=f"{col} (raw units)", ylabel="Interactions")
        px = x[x > 0]
        if len(px) > 1 and px.max() > px.min():
            le = np.logspace(np.log10(px.min()), np.log10(px.max()), 80)
            lc, _ = np.histogram(px, bins=le)
            axes[row, 1].bar(le[:-1], lc, width=np.diff(le), align="edge", color="#55A868")
            axes[row, 1].set_xscale("log")
        m = stats[col]
        axes[row, 1].axvline(m["median"], color="darkgreen", ls="--", label=f"median = {m['median']:,.0f}")
        axes[row, 1].axvline(m["mean"], color="crimson", ls="--", label=f"mean = {m['mean']:,.0f}")
        axes[row, 1].set(title=f"{col} (log x-axis, > 0 only)", xlabel=f"{col} (raw units, log scale)", ylabel="Interactions")
        axes[row, 1].legend()
    C.save_fig(ctx, fig, "duration_distributions")

    # Boxplots (sample)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, col, color in zip(axes, ("watch_ratio", "play_duration", "video_duration"), ("#8172B3", "#C44E52", "#4C72B0")):
        v = s.loc[s[col] > 0, col]
        sns.boxplot(y=v, ax=ax, color=color, flierprops=dict(markersize=1.5, alpha=0.25))
        ax.set_yscale("log")
        ax.set(title=f"{col}", ylabel=f"{col} (log scale)", xlabel=f"sample of {len(s):,} rows")
    C.save_fig(ctx, fig, "watch_boxplots")

    # play vs video duration hexbin (sample)
    sp = s[(s["play_duration"] > 0) & (s["video_duration"] > 0)]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    hb = ax.hexbin(sp["video_duration"], sp["play_duration"], gridsize=70, xscale="log", yscale="log",
                   bins="log", mincnt=1, cmap="viridis")
    lo = float(min(sp["video_duration"].min(), sp["play_duration"].min()))
    hi = float(max(sp["video_duration"].max(), sp["play_duration"].max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="play = video (watch ratio 1)")
    fig.colorbar(hb, ax=ax, label="log10(count)")
    pv = F["play_vs_video"]
    ax.set(title="Play duration vs video duration (sample)", xlabel="video_duration (raw units, log)",
           ylabel="play_duration (raw units, log)")
    ax.text(0.03, 0.96, f"Spearman rho = {pv['spearman']:.3f}\n{pv['share_play_exceeds_video_pct']:.1f}% rows play > video",
            transform=ax.transAxes, va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.legend(loc="lower right")
    C.save_fig(ctx, fig, "play_vs_video_duration")

    # extreme values
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ts = [str(t) for t in EXTREME_THRESHOLDS]
    bars = axes[0].bar([f"> {t}" for t in ts], [max(thr[t]["count"], 0.5) for t in ts], color="#C44E52")
    axes[0].set_yscale("log")
    for b, t in zip(bars, ts):
        axes[0].annotate(f"{thr[t]['count']:,}\n({thr[t]['pct']:.3f}%)", (b.get_x() + b.get_width() / 2, b.get_height()),
                         ha="center", va="bottom", fontsize=8)
    axes[0].set(title="Extreme watch ratios (flagged, kept)", xlabel="watch_ratio threshold", ylabel="Rows (log scale)")
    if len(ext) > 1:
        sv = s.loc[s["video_duration"] > 0, "video_duration"]
        le = np.logspace(np.log10(max(1, min(sv.min(), ext["video_duration"].min()))),
                         np.log10(max(sv.max(), ext["video_duration"].max())), 50)
        axes[1].hist(sv, bins=le, density=True, alpha=0.55, label="all interactions (sample)", color="#4C72B0")
        axes[1].hist(ext["video_duration"][ext["video_duration"] > 0], bins=le, density=True, alpha=0.55,
                     label=f"watch_ratio > {EXTREME_FLAG}", color="#C44E52")
        axes[1].set_xscale("log")
        axes[1].legend()
    axes[1].set(title="Video duration of extreme-ratio rows vs all rows", xlabel="video_duration (raw units, log)",
                ylabel="Density")
    C.save_fig(ctx, fig, "extreme_watch_ratio_analysis")


# --------------------------------------------------------------------------- #
# Section 4: engagement relationships
# --------------------------------------------------------------------------- #

def binned_engagement(x: pd.Series, y: pd.Series, n_bins: int = N_BINS) -> pd.DataFrame:
    """Quantile-bin x and summarise y; report the actual bin count if ties collapse edges."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    xv = pd.to_numeric(pd.Series(x).reset_index(drop=True), errors="coerce")
    yv = pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")
    if len(xv) != len(yv):
        raise ValueError("x and y must have equal lengths.")
    valid = xv.notna() & yv.notna() & np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[valid].reset_index(drop=True), yv[valid].reset_index(drop=True)
    if xv.empty:
        return pd.DataFrame(columns=[
            "bin", "count", "mean", "median", "q25", "q75",
            "x_low", "x_high", "n_bins_actual",
        ])

    edges = np.unique(np.quantile(xv.to_numpy(dtype="float64"), np.linspace(0, 1, n_bins + 1)))
    if len(edges) == 1:
        codes = np.zeros(len(xv), dtype=np.int64)
        lows = highs = np.array([float(edges[0])])
    else:
        codes = np.searchsorted(edges[1:-1], xv.to_numpy(dtype="float64"), side="left")
        lows, highs = edges[:-1], edges[1:]

    grouped = yv.groupby(codes)
    out = grouped.agg(count="count", mean="mean", median="median")
    out["q25"] = grouped.quantile(0.25)
    out["q75"] = grouped.quantile(0.75)
    actual_bins = len(lows)
    out = out.reindex(range(actual_bins))
    out["x_low"] = lows
    out["x_high"] = highs
    out["n_bins_actual"] = actual_bins
    out.index.name = "bin"
    return out.reset_index()



def run_engagement(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()

    s = ctx.sample(df)
    wr = df["watch_ratio"]

    # ---------------------------------------------------------
    # 1. Interaction-level duration analysis
    # ---------------------------------------------------------
    vd_tbl = binned_engagement(df["video_duration"], wr)
    pd_tbl = binned_engagement(df["play_duration"], wr)

    C.save_table(ctx, vd_tbl, "watch_ratio_by_video_duration_decile")
    C.save_table(ctx, pd_tbl, "watch_ratio_by_play_duration_decile")

    # ---------------------------------------------------------
    # 2. Obtain video-level summary
    # ---------------------------------------------------------
    vs = ctx.cache.get("video_summary")

    if vs is None:
        vs = build_video_summary(df)
        ctx.cache["video_summary"] = vs

    vs = vs.copy()

    required = {
        "video_id",
        "n_interactions",
        "n_unique_viewers",
        "avg_watch_ratio",
        "median_watch_ratio",
        "video_duration",
    }

    missing = required.difference(vs.columns)

    if missing:
        raise ValueError(
            f"Video summary is missing columns: {sorted(missing)}"
        )

    if vs.empty:
        raise ValueError("Video summary is empty.")

    # ---------------------------------------------------------
    # 3. Assign videos to duration groups
    # ---------------------------------------------------------
    # Use video-level median duration as represented in video_summary.
    # Videos with similar durations are compared with each other.

    duration_bins = pd.qcut(
        vs["video_duration"],
        q=N_BINS,
        labels=False,
        duplicates="drop",
    )
    if duration_bins.isna().all():
        duration_bins = pd.Series(0, index=vs.index, dtype="int64")
    else:
        duration_bins = duration_bins.astype("Int64").fillna(0).astype("int64")
    vs["duration_bin"] = duration_bins
    actual_duration_bins = int(vs["duration_bin"].nunique())

    # Median video-level mean watch ratio within each duration group.
    duration_reference = (
        vs.groupby("duration_bin")["avg_watch_ratio"]
        .transform("median")
    )

    # Fallback for an invalid duration-group reference.
    global_reference = float(vs["avg_watch_ratio"].median())

    duration_reference = duration_reference.replace(
        [np.inf, -np.inf], np.nan
    )

    duration_reference = duration_reference.fillna(global_reference)

    if (duration_reference <= 0).any():
        raise ValueError(
            "Non-positive duration reference encountered."
        )

    vs["duration_reference"] = duration_reference

    # ---------------------------------------------------------
    # 4. Calculate duration-adjusted engagement
    # ---------------------------------------------------------
    # 1.0 = performs at the median of its duration group.
    # 2.0 = twice that group's median.
    # 0.5 = half that group's median.

    vs["adj_engagement"] = (
        vs["avg_watch_ratio"] / vs["duration_reference"]
    )

    if not np.isfinite(vs["adj_engagement"]).all():
        raise ValueError(
            "Invalid values found in duration-adjusted engagement."
        )

    # ---------------------------------------------------------
    # 5. Apply shrinkage toward a neutral baseline
    # ---------------------------------------------------------
    # A neutral adjusted score is 1.0.
    # Low-interaction videos are pulled more strongly toward 1.0.
    # High-interaction videos retain more of their observed score.

    prior_mean = 1.0
    prior_strength = SHRINKAGE_PRIOR_STRENGTH

    vs["smoothed_adj_engagement"] = (
        (
            vs["n_interactions"] * vs["adj_engagement"]
            + prior_strength * prior_mean
        )
        / (vs["n_interactions"] + prior_strength)
    )

    if not np.isfinite(vs["smoothed_adj_engagement"]).all():
        raise ValueError(
            "Invalid values found in smoothed engagement."
        )

    # ---------------------------------------------------------
    # 6. Select reliable videos
    # ---------------------------------------------------------
    min_n = int(
        min(
            MIN_INTERACTIONS_FOR_RANKING,
            max(1, vs["n_interactions"].median()),
        )
    )

    eligible = vs.loc[
        vs["n_interactions"] >= min_n
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No videos meet the minimum interaction threshold."
        )

    # ---------------------------------------------------------
    # 7. Identify high-popularity / low-engagement videos
    #    and low-popularity / high-engagement videos
    # ---------------------------------------------------------
    p75_n = float(
        eligible["n_interactions"].quantile(0.75)
    )

    p25_n = float(
        eligible["n_interactions"].quantile(0.25)
    )

    p25_e = float(
        eligible["smoothed_adj_engagement"].quantile(0.25)
    )

    p75_e = float(
        eligible["smoothed_adj_engagement"].quantile(0.75)
    )

    hi_pop_lo_eng = eligible[
        (eligible["n_interactions"] >= p75_n)
        & (
            eligible["smoothed_adj_engagement"] <= p25_e
        )
    ]

    lo_pop_hi_eng = eligible[
        (eligible["n_interactions"] <= p25_n)
        & (
            eligible["smoothed_adj_engagement"] >= p75_e
        )
    ]

    cols = [
        "video_id",
        "n_interactions",
        "n_unique_viewers",
        "avg_watch_ratio",
        "median_watch_ratio",
        "duration_reference",
        "adj_engagement",
        "smoothed_adj_engagement",
        "video_duration",
    ]

    C.save_table(
        ctx,
        hi_pop_lo_eng.sort_values(
            "n_interactions", ascending=False
        )[cols],
        "high_interactions_low_engagement_videos",
    )

    C.save_table(
        ctx,
        lo_pop_hi_eng.sort_values(
            "smoothed_adj_engagement", ascending=False
        )[cols],
        "low_views_high_engagement_videos",
    )

    C.save_table(
        ctx,
        vs,
        "video_summary_with_adjusted_engagement",
    )

    # ---------------------------------------------------------
    # 8. Popularity quartile analysis
    # ---------------------------------------------------------
    vs["popularity_quartile"] = pd.qcut(
        vs["n_interactions"].rank(method="first"),
        4,
        labels=[
            "Q1 (least popular)",
            "Q2",
            "Q3",
            "Q4 (most popular)",
        ],
    )

    quart = (
        vs.groupby(
            "popularity_quartile",
            observed=True,
        )
        .agg(
            n_videos=("video_id", "size"),
            mean_interactions=("n_interactions", "mean"),
            mean_avg_watch_ratio=("avg_watch_ratio", "mean"),
            median_avg_watch_ratio=("avg_watch_ratio", "median"),
            mean_adj_engagement=("adj_engagement", "mean"),
            mean_smoothed_adj_engagement=(
                "smoothed_adj_engagement", "mean"
            ),
            mean_video_duration=("video_duration", "mean"),
        )
        .reset_index()
    )

    C.save_table(
        ctx,
        quart,
        "engagement_by_popularity_quartile",
    )

    # ---------------------------------------------------------
    # 9. Correlation analysis
    # ---------------------------------------------------------
    popularity_findings = {
        "spearman_interactions_vs_avg_watch_ratio": (
            C.spearman(
                vs["n_interactions"],
                vs["avg_watch_ratio"],
            )
        ),

        "spearman_unique_viewers_vs_avg_watch_ratio": (
            C.spearman(
                vs["n_unique_viewers"],
                vs["avg_watch_ratio"],
            )
        ),

        "spearman_interactions_vs_adj_engagement": (
            C.spearman(
                vs["n_interactions"],
                vs["adj_engagement"],
            )
        ),

        "spearman_interactions_vs_smoothed_adj_engagement": (
            C.spearman(
                vs["n_interactions"],
                vs["smoothed_adj_engagement"],
            )
        ),

        "spearman_video_duration_vs_avg_watch_ratio": (
            C.spearman(
                vs["video_duration"],
                vs["avg_watch_ratio"],
            )
        ),

        "quartile_table": quart.to_dict("records"),

        "thresholds": {
            "eligible_min_interactions": min_n,
            "popular_min_interactions_p75_eligible": p75_n,
            "unpopular_max_interactions_p25_eligible": p25_n,
            "low_engagement_max_smoothed_adjusted_p25": p25_e,
            "high_engagement_min_smoothed_adjusted_p75": p75_e,
            "shrinkage_prior_strength": prior_strength,
            "prior_mean_adjusted_engagement": prior_mean,
            "prior_method": "Fixed neutral baseline of 1.0",
            "eligible_video_count": int(len(eligible)),
            "duration_bins_requested": N_BINS,
            "duration_bins_actual": actual_duration_bins,
            "duration_adjustment_note": (
                "Exploratory heuristic: each video's mean watch ratio is divided by the "
                "median video-level mean within its duration quantile group; this is not "
                "a causal or Bayesian estimate."
            ),
        },

        "n_high_interactions_low_engagement": int(
            len(hi_pop_lo_eng)
        ),

        "n_low_views_high_engagement": int(
            len(lo_pop_hi_eng)
        ),

        "examples_high_interactions_low_engagement": (
            hi_pop_lo_eng.nlargest(
                5, "n_interactions"
            )[cols].to_dict("records")
        ),

        "examples_low_views_high_engagement": (
            lo_pop_hi_eng.nlargest(
                5, "smoothed_adj_engagement"
            )[cols].to_dict("records")
        ),
    }

    findings = {
        "video_duration_vs_watch_ratio": {
            "spearman_sample": C.spearman(
                s["video_duration"],
                s["watch_ratio"],
            ),
            "sample_size": int(len(s)),
            "quantile_bins_requested": N_BINS,
            "quantile_bins_actual": int(len(vd_tbl)),
            "table": vd_tbl.to_dict("records"),
        },

        "play_duration_vs_watch_ratio": {
            "spearman_sample": C.spearman(
                s["play_duration"],
                s["watch_ratio"],
            ),
            "quantile_bins_requested": N_BINS,
            "quantile_bins_actual": int(len(pd_tbl)),
            "table": pd_tbl.to_dict("records"),
        },

        "popularity_vs_engagement": popularity_findings,
    }

    # ---------------------------------------------------------
    # 10. Visualisations
    # ---------------------------------------------------------
    _plot_engagement(
        ctx,
        vd_tbl,
        pd_tbl,
        vs,
        hi_pop_lo_eng,
        lo_pop_hi_eng,
        quart,
        findings,
        (p75_n, p25_n, p25_e, p75_e),
    )

    return findings


def _band_plot(ax, tbl, xlabel, title):
    xs = np.arange(len(tbl))
    ax.fill_between(xs, tbl["q25"], tbl["q75"], alpha=0.25, color="#4C72B0", label="interquartile range")
    ax.plot(xs, tbl["median"], "o-", color="#4C72B0", label="median watch_ratio")
    ax.plot(xs, tbl["mean"], "s--", color="#DD8452", label="mean watch_ratio")
    ax.axhline(1.0, color="black", ls=":", lw=1)
    ax.set_xticks(xs, [f"{h:,.0f}" for h in tbl["x_high"]], rotation=45, ha="right")
    ax.set(title=title, xlabel=xlabel, ylabel="watch_ratio")
    ax.legend(fontsize=8)


def _plot_engagement(ctx, vd_tbl, pd_tbl, vs, hp, lp, quart, F, thr) -> None:
    p75_n, p25_n, p25_e, p75_e = thr
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    _band_plot(ax, vd_tbl, "Upper bound of video_duration decile (raw units)", "Watch ratio by video duration (all rows, deciles)")
    rho = F["video_duration_vs_watch_ratio"]["spearman_sample"]
    if rho is not None:
        ax.text(0.03, 0.04, f"Spearman rho (sample) = {rho:.3f}", transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    C.save_fig(ctx, fig, "video_duration_vs_watch_ratio")

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    _band_plot(ax, pd_tbl, "Upper bound of play_duration decile (raw units)", "Watch ratio by play duration (all rows, deciles)")
    C.save_fig(ctx, fig, "play_duration_vs_watch_ratio")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.scatter(vs["n_interactions"], vs["smoothed_adj_engagement"], s=8, alpha=0.3, color="#8C8C8C", label="other videos")
    ax.scatter(hp["n_interactions"], hp["smoothed_adj_engagement"], s=14, color="#C44E52", label=f"high popularity, low adjusted engagement (n={len(hp)})")
    ax.scatter(lp["n_interactions"], lp["smoothed_adj_engagement"], s=14, color="#55A868", label=f"lower popularity, high adjusted engagement (n={len(lp)})")
    ax.axvline(p75_n, color="grey", ls="--", lw=0.8)
    ax.axvline(p25_n, color="grey", ls="--", lw=0.8)
    ax.axhline(p25_e, color="grey", ls="--", lw=0.8)
    ax.axhline(p75_e, color="grey", ls="--", lw=0.8)
    ax.set_xscale("log")
    r = F["popularity_vs_engagement"]["spearman_interactions_vs_smoothed_adj_engagement"]
    ax.set(title="Video popularity vs smoothed, duration-adjusted engagement", xlabel="Total interactions per video (log scale)",
           ylabel="Smoothed duration-adjusted engagement")
    if r is not None:
        ax.text(0.02, 0.96, f"Spearman rho = {r:.3f}", transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    ax.bar(np.arange(len(quart)), quart["mean_avg_watch_ratio"], color="#4C72B0")
    ax.set_xticks(np.arange(len(quart)), [str(l).split(" ")[0] for l in quart["popularity_quartile"]])
    ax.axhline(1.0, color="black", ls=":")
    ax.set(title="Mean engagement by popularity quartile", xlabel="Popularity quartile (Q4 = most popular)",
           ylabel="Mean of video mean watch ratio")
    C.save_fig(ctx, fig, "popularity_vs_engagement")


# --------------------------------------------------------------------------- #
# Repeat viewing
# --------------------------------------------------------------------------- #


def run_repeat_viewing(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    """
    Analyse repeated views of the same (user, video) pair.

    Distinguishes:
      1. Distribution of unique user-video pairs by number of views.
      2. Share of all interaction events contributed by those pairs.
      3. Repeat events: every view after the first view of a pair.

    Rows are sorted by pair and timestamp. Equal timestamps are flagged
    because their within-timestamp event order cannot be established.
    """
    ctx.ensure_dirs()
    C.apply_style()

    n = len(df)
    if n == 0:
        raise ValueError("Cannot run repeat-viewing analysis on an empty dataset.")

    required = {"user_id", "video_id", "timestamp", "watch_ratio"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    ts_info = C.get_ts_info(ctx, df)

    # ---------------------------------------------------------
    # 1. Construct a unique key for every user-video pair
    # ---------------------------------------------------------
    uid = df["user_id"].to_numpy(dtype=np.int64)
    vid = df["video_id"].to_numpy(dtype=np.int64)

    if uid.min() < 0 or vid.min() < 0:
        raise ValueError("Negative user_id/video_id values are not supported.")

    video_base = int(vid.max()) + 1
    if uid.max() > (np.iinfo(np.int64).max - int(vid.max())) // video_base:
        raise OverflowError("User-video pair key would overflow int64.")

    pair_key = uid * video_base + vid

    del uid, vid

    # ---------------------------------------------------------
    # 2. Sort by pair, then timestamp
    # ---------------------------------------------------------
    timestamps = df["timestamp"].to_numpy(dtype=np.float64)

    if not np.isfinite(timestamps).all():
        raise ValueError("Non-finite timestamps found in repeat-viewing analysis.")

    order = np.lexsort((timestamps, pair_key))

    sorted_keys = pair_key[order]
    sorted_timestamps = timestamps[order]
    sorted_watch_ratio = df["watch_ratio"].to_numpy(dtype=np.float64)[order]

    del pair_key, order, timestamps

    # ---------------------------------------------------------
    # 3. Identify pair boundaries and calculate views per pair
    # ---------------------------------------------------------
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    new_group[1:] = sorted_keys[1:] != sorted_keys[:-1]

    del sorted_keys

    starts = np.flatnonzero(new_group)
    pair_counts = np.diff(np.append(starts, n))

    n_pairs = int(len(pair_counts))
    total_interactions = int(n)

    if int(pair_counts.sum()) != n:
        raise AssertionError("Pair counts do not sum to total interactions.")

    # Group ID and occurrence number for each sorted interaction
    group_id = np.cumsum(new_group, dtype=np.int64) - 1
    occurrence = np.arange(n, dtype=np.int64) - starts[group_id]

    row_pair_count = pair_counts[group_id]

    # ---------------------------------------------------------
    # 4. Calculate repeat-viewing statistics
    # ---------------------------------------------------------
    repeat_interactions = total_interactions - n_pairs
    repeated_pairs = int(np.count_nonzero(pair_counts > 1))
    single_view_pairs = n_pairs - repeated_pairs

    pct_pairs_once = 100.0 * single_view_pairs / n_pairs
    pct_pairs_repeated = 100.0 * repeated_pairs / n_pairs

    repeat_share_of_interactions = (
        100.0 * repeat_interactions / total_interactions
    )

    # ---------------------------------------------------------
    # 5. Distribution by number of views per pair
    # ---------------------------------------------------------
    # Bucket 5 represents five or more views.
    bucket = np.minimum(pair_counts, 5)

    pair_counts_by_bucket = np.bincount(
        bucket, minlength=6
    )[1:6]

    interactions_by_bucket = np.bincount(
        bucket, weights=pair_counts, minlength=6
    )[1:6].astype(np.int64)

    labels = ["1", "2", "3", "4", "5+"]

    dist = pd.DataFrame({
        "views_of_same_video": labels,
        "pairs": pair_counts_by_bucket,
        "pct_of_pairs": 100.0 * pair_counts_by_bucket / n_pairs,
        "interactions": interactions_by_bucket,
        "pct_of_interactions": (
            100.0 * interactions_by_bucket / total_interactions
        ),
    })

    # Validate both distributions.
    if not np.isclose(dist["pct_of_pairs"].sum(), 100.0):
        raise AssertionError("Pair distribution does not sum to 100%.")

    if not np.isclose(dist["pct_of_interactions"].sum(), 100.0):
        raise AssertionError("Interaction distribution does not sum to 100%.")

    if int(dist["pairs"].sum()) != n_pairs:
        raise AssertionError("Distribution pair counts are inconsistent.")

    if int(dist["interactions"].sum()) != total_interactions:
        raise AssertionError("Distribution interaction counts are inconsistent.")

    C.save_table(ctx, dist, "repeat_viewing_distribution")

    # ---------------------------------------------------------
    # 6. Watch ratio by occurrence number
    # ---------------------------------------------------------
    occurrence_bucket = np.minimum(occurrence, 4)

    by_occurrence = (
        pd.DataFrame({
            "occurrence": occurrence_bucket,
            "watch_ratio": sorted_watch_ratio,
        })
        .groupby("occurrence")["watch_ratio"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )

    view_labels = ["1st", "2nd", "3rd", "4th", "5th+"]

    by_occurrence["view_number"] = [
        view_labels[int(i)] for i in by_occurrence["occurrence"]
    ]

    C.save_table(ctx, by_occurrence, "watch_ratio_by_view_number")

    # ---------------------------------------------------------
    # 7. Compare single-view and repeated-view pairs
    # ---------------------------------------------------------
    single_view_rows = row_pair_count == 1
    repeated_view_rows = row_pair_count > 1

    single_mean = (
        float(sorted_watch_ratio[single_view_rows].mean())
        if single_view_rows.any() else None
    )

    repeated_mean = (
        float(sorted_watch_ratio[repeated_view_rows].mean())
        if repeated_view_rows.any() else None
    )

    # ---------------------------------------------------------
    # 8. Time between consecutive views of the same pair
    # ---------------------------------------------------------
    gap_info = None

    same_pair_adjacent = ~new_group[1:]

    timestamp_ties = int(
        np.count_nonzero(
            same_pair_adjacent
            & (sorted_timestamps[1:] == sorted_timestamps[:-1])
        )
    )

    if ts_info["divisor"] and repeat_interactions > 0:
        adjacent_deltas = sorted_timestamps[1:] - sorted_timestamps[:-1]
        non_tied_repeat_transition = same_pair_adjacent & (adjacent_deltas > 0)
        gaps = adjacent_deltas[non_tied_repeat_transition] / ts_info["divisor"]

        if np.any(gaps < 0):
            raise AssertionError("Negative time gaps found after sorting.")

        gap_info = {
            "unit": "seconds",
            "n_gaps": int(len(gaps)),
            "n_tied_transitions_excluded": timestamp_ties,
            "median": float(np.median(gaps)) if len(gaps) else None,
            "p25": float(np.quantile(gaps, 0.25)) if len(gaps) else None,
            "p75": float(np.quantile(gaps, 0.75)) if len(gaps) else None,
            "share_within_1h_pct": 100.0 * float((gaps <= 3600).mean()) if len(gaps) else None,
            "share_within_1d_pct": 100.0 * float((gaps <= 86400).mean()) if len(gaps) else None,
            "share_within_7d_pct": 100.0 * float((gaps <= 7 * 86400).mean()) if len(gaps) else None,
        }

    # ---------------------------------------------------------
    # 9. Findings
    # ---------------------------------------------------------
    findings = {
        "unique_pairs": n_pairs,
        "total_interactions": total_interactions,
        "repeat_interactions": int(repeat_interactions),

        # Repeat events = interactions after the first view of each pair.
        "repeat_share_pct": repeat_share_of_interactions,

        "single_view_pairs": int(single_view_pairs),
        "repeated_pairs": int(repeated_pairs),
        "pct_pairs_viewed_once": pct_pairs_once,
        "pct_pairs_viewed_more_than_once": pct_pairs_repeated,

        "pct_interactions_from_single_view_pairs": float(
            dist.loc[dist["views_of_same_video"] == "1", "pct_of_interactions"].iloc[0]
        ),

        # All interactions belonging to pairs with 2+ views,
        # including the first view of those pairs.
        "pct_interactions_from_repeated_pairs": float(
            dist.loc[
                dist["views_of_same_video"].isin(["2", "3", "4", "5+"]),
                "pct_of_interactions"
            ].sum()
        ),

        "mean_views_per_pair": float(pair_counts.mean()),
        "max_views_per_pair": int(pair_counts.max()),

        "adjacent_same_pair_timestamp_ties": timestamp_ties,
        "occurrence_order_note": (
            "When multiple events for the same user-video pair share an identical timestamp, "
            "their within-timestamp order is unknowable. Occurrence numbers for tied rows are "
            "therefore deterministic only, not evidence of true first/second view order."
        ),

        "distribution": dist.to_dict("records"),
        "watch_ratio_by_view_number": by_occurrence.to_dict("records"),

        "mean_watch_ratio_single_view_pairs": single_mean,
        "mean_watch_ratio_repeated_pairs": repeated_mean,

        "gap_between_repeat_views": gap_info,
    }

    # ---------------------------------------------------------
    # 10. Visualisations: pair distribution and interaction distribution
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    bars1 = axes[0].bar(
        dist["views_of_same_video"],
        dist["pct_of_pairs"],
        color="#4C72B0",
    )
    axes[0].bar_label(bars1, fmt="%.1f%%", padding=2)

    axes[0].set(
        title="Distribution of user-video pairs by view count",
        xlabel="Views of the same video by the same user",
        ylabel="% of unique user-video pairs",
    )

    bars2 = axes[1].bar(
        dist["views_of_same_video"],
        dist["pct_of_interactions"],
        color="#55A868",
    )
    axes[1].bar_label(bars2, fmt="%.1f%%", padding=2)

    axes[1].set(
        title="Interactions contributed by each pair group",
        xlabel="Views of the same video by the same user",
        ylabel="% of all interaction events",
    )

    C.save_fig(ctx, fig, "repeat_viewing_distribution_comparison")

    # Watch ratio by view number
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        by_occurrence["view_number"],
        by_occurrence["mean"],
        "o-",
        label="Mean watch ratio",
        color="#4C72B0",
    )

    ax.plot(
        by_occurrence["view_number"],
        by_occurrence["median"],
        "s--",
        label="Median watch ratio",
        color="#DD8452",
    )

    ax.axhline(1.0, color="black", ls=":")

    ax.set(
        title="Watch ratio by occurrence number",
        xlabel="View number for the same user-video pair",
        ylabel="Watch ratio",
    )

    ax.legend()
    C.save_fig(ctx, fig, "watch_ratio_by_view_number")

    return findings


def run(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    return {"watch": run_watch_behaviour(df, ctx), "engagement": run_engagement(df, ctx),
            "repeat": run_repeat_viewing(df, ctx)}


if __name__ == "__main__":
    sys.exit(C.standalone_main("engagement", run))
