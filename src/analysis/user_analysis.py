"""
User behaviour analysis (EDA section 1).

Aggregates the cleaned interactions per user with a single groupby, classifies users into
low / medium / high activity, and saves tables + figures. Reads data only; never modifies it.

Run on its own from the project root:   python src/analysis/user_analysis.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import eda_common as C

log = logging.getLogger("eda.user")

# Activity levels are defined RELATIVE to the median user so the rule adapts to the data:
#   low    : fewer than LOW_FACTOR  x median interactions
#   high   : more than  HIGH_FACTOR x median interactions
#   medium : everything in between
LOW_FACTOR = 0.5
HIGH_FACTOR = 2.0
TOP_N = 20


def build_user_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per user. Repeat interactions count events beyond the first per video."""
    required = {"user_id", "video_id", "play_duration", "watch_ratio"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for user analysis: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot build user summaries from an empty dataset.")
    if df["user_id"].isna().any() or df["video_id"].isna().any():
        raise ValueError("user_id and video_id must not contain missing values.")
    g = df.groupby("user_id", observed=True)
    us = g.agg(
        n_interactions=("video_id", "size"),
        avg_play_duration=("play_duration", "mean"),
        median_play_duration=("play_duration", "median"),
        avg_watch_ratio=("watch_ratio", "mean"),
        median_watch_ratio=("watch_ratio", "median"),
    )
    us["n_unique_videos"] = g["video_id"].nunique()
    us["n_repeat_interactions"] = us["n_interactions"] - us["n_unique_videos"]
    us["repeat_rate"] = us["n_repeat_interactions"] / us["n_interactions"]
    us["share_watch_ratio_gt_1"] = df["watch_ratio"].gt(1).groupby(df["user_id"]).mean()

    if not us.index.is_unique:
        raise AssertionError("User aggregation did not produce one row per user.")
    if int(us["n_interactions"].sum()) != len(df):
        raise AssertionError("Per-user interaction counts do not sum to input rows.")
    if (us["n_unique_videos"] > us["n_interactions"]).any():
        raise AssertionError("A user's unique-video count exceeds their interactions.")
    if (us["n_repeat_interactions"] < 0).any() or not us["repeat_rate"].between(0, 1).all():
        raise AssertionError("Invalid per-user repeat interaction statistics.")
    return us.reset_index()


def classify_activity(n_interactions: pd.Series) -> tuple[np.ndarray, dict]:
    median = float(n_interactions.median())
    low_thr, high_thr = LOW_FACTOR * median, HIGH_FACTOR * median
    level = np.select([n_interactions < low_thr, n_interactions > high_thr], ["low", "high"], default="medium")
    return level, {"median": median, "low_threshold": low_thr, "high_threshold": high_thr}


def run(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()
    log.info("Building per-user aggregates")

    us = build_user_summary(df)
    level, thresholds = classify_activity(us["n_interactions"])
    us["activity_level"] = level
    C.save_table(ctx, us, "user_summary")

    n_users = len(us)
    total = int(us["n_interactions"].sum())

    # Activity-level table
    lv = (us.groupby("activity_level")
            .agg(n_users=("user_id", "size"), interactions=("n_interactions", "sum"),
                 avg_watch_ratio=("avg_watch_ratio", "mean"),
                 avg_interactions=("n_interactions", "mean"))
            .reindex(["low", "medium", "high"]).fillna(0).reset_index())
    lv["pct_users"] = 100 * lv["n_users"] / n_users
    lv["pct_interactions"] = 100 * lv["interactions"] / total
    C.save_table(ctx, lv, "user_activity_levels")

    top = us.nlargest(TOP_N, "n_interactions")[
        ["user_id", "n_interactions", "n_unique_videos", "repeat_rate", "avg_play_duration", "avg_watch_ratio"]]
    C.save_table(ctx, top, "top_users_by_interactions")

    # Concentration of activity across users
    counts_desc = np.sort(us["n_interactions"].to_numpy())[::-1]

    findings = {
        "n_users": n_users,
        "total_interactions": total,
        "interactions_per_user": C.series_summary(us["n_interactions"]),
        "unique_videos_per_user": C.series_summary(us["n_unique_videos"]),
        "avg_play_duration_per_user": C.series_summary(us["avg_play_duration"]),
        "avg_watch_ratio_per_user": C.series_summary(us["avg_watch_ratio"]),
        "repeat_rate_per_user": C.series_summary(us["repeat_rate"]),
        "users_with_repeat_interactions_pct": 100.0 * float((us["n_repeat_interactions"] > 0).mean()),
        "repeat_interactions_definition": (
            "Interaction events beyond the first event for each distinct video watched by a user; "
            "not the percentage of videos a user revisited."
        ),
        "gini_user_activity": C.gini(us["n_interactions"]),
        "top_1pct_users_share": C.top_share(counts_desc, 0.01),
        "top_10pct_users_share": C.top_share(counts_desc, 0.10),
        "activity_levels": {**thresholds, "low_factor": LOW_FACTOR, "high_factor": HIGH_FACTOR,
                            "table": lv.to_dict("records")},
        "spearman_activity_vs_avg_watch_ratio": C.spearman(us["n_interactions"], us["avg_watch_ratio"]),
        "top_users": top.head(10).to_dict("records"),
    }

    _plot_all(ctx, us, lv, top, findings)
    return findings


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _plot_all(ctx, us, lv, top, F) -> None:
    ipu = F["interactions_per_user"]

    # 1) Distribution of interactions per user (linear + log x)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(us["n_interactions"], bins=50, ax=axes[0], color="#4C72B0")
    axes[0].axvline(ipu["mean"], color="crimson", ls="--", label=f"mean = {ipu['mean']:,.0f}")
    axes[0].axvline(ipu["median"], color="darkgreen", ls="--", label=f"median = {ipu['median']:,.0f}")
    axes[0].set(title="Interactions per user", xlabel="Interactions per user", ylabel="Number of users")
    axes[0].legend()
    sns.histplot(us["n_interactions"], bins=50, log_scale=True, ax=axes[1], color="#55A868")
    axes[1].set(title="Interactions per user (log x-axis)", xlabel="Interactions per user (log scale)",
                ylabel="Number of users")
    C.save_fig(ctx, fig, "user_interactions_distribution")

    # 2) Activity levels: share of users vs share of interactions
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(lv))
    w = 0.38
    b1 = ax.bar(x - w / 2, lv["pct_users"], w, label="% of users", color="#4C72B0")
    b2 = ax.bar(x + w / 2, lv["pct_interactions"], w, label="% of interactions", color="#DD8452")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
    thr = F["activity_levels"]
    ax.set_xticks(x, [f"{l}\n" + {"low": f"< {thr['low_threshold']:,.0f}",
                                    "medium": f"{thr['low_threshold']:,.0f} - {thr['high_threshold']:,.0f}",
                                    "high": f"> {thr['high_threshold']:,.0f}"}[l] for l in lv["activity_level"]])
    ax.set(title="User activity levels (relative to median user)", xlabel="Activity level (interactions per user)",
           ylabel="Percent")
    ax.legend()
    C.save_fig(ctx, fig, "user_activity_levels")

    # 3) Average watch ratio and play duration per user
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(us["avg_watch_ratio"], bins=50, ax=axes[0], color="#8172B3")
    m = F["avg_watch_ratio_per_user"]
    axes[0].axvline(m["median"], color="darkgreen", ls="--", label=f"median = {m['median']:.2f}")
    axes[0].axvline(1.0, color="black", ls=":", label="watch ratio = 1")
    axes[0].set(title="Average watch ratio per user", xlabel="Mean watch ratio of the user", ylabel="Number of users")
    axes[0].legend()
    sns.histplot(us["avg_play_duration"], bins=50, ax=axes[1], color="#C44E52")
    p = F["avg_play_duration_per_user"]
    axes[1].axvline(p["median"], color="darkgreen", ls="--", label=f"median = {p['median']:,.0f}")
    axes[1].set(title="Average play duration per user", xlabel="Mean play_duration of the user (raw units)",
                ylabel="Number of users")
    axes[1].legend()
    C.save_fig(ctx, fig, "user_avg_watch_ratio_and_play_duration")

    # 4) Activity vs engagement (one point per user = full data, no sampling needed)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(us["n_interactions"], us["avg_watch_ratio"], s=9, alpha=0.35, color="#4C72B0")
    ax.set_xscale("log")
    rho = F["spearman_activity_vs_avg_watch_ratio"]
    ax.set(title="User activity vs average watch ratio", xlabel="Interactions per user (log scale)",
           ylabel="Mean watch ratio per user")
    if rho is not None:
        ax.text(0.02, 0.96, f"Spearman rho = {rho:.3f}", transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    C.save_fig(ctx, fig, "user_activity_vs_engagement")

    # 5) Most active users
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(top["user_id"].astype(str).iloc[::-1], top["n_interactions"].iloc[::-1], color="#4C72B0")
    ax.set(title=f"Top {len(top)} most active users", xlabel="Total interactions", ylabel="user_id")
    C.save_fig(ctx, fig, "top_users_by_interactions")


if __name__ == "__main__":
    sys.exit(C.standalone_main("user", run))
