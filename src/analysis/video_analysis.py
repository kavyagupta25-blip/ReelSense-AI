"""
Video popularity (EDA section 2) and long-tail (EDA section 6) analysis.

Key distinction kept throughout:
    n_interactions    = rows (a user can watch the same video several times)
    n_unique_viewers  = distinct users who interacted with the video

No dense user-item matrix is built; everything is a groupby or a 1-D array operation.

Run on its own from the project root:   python src/analysis/video_analysis.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import eda_common as C

log = logging.getLogger("eda.video")

TOP_N = 20
# A video's mean watch ratio is noisy when it has few interactions, so "most engaging"
# rankings only consider videos with at least this many interactions (capped by the median).
MIN_INTERACTIONS_FOR_RANKING = 50
TOP_FRACTIONS = (0.01, 0.05, 0.10, 0.20)
SHARE_TARGETS = (0.50, 0.80, 0.90)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def build_video_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per video: total interactions vs unique viewers, plus engagement means."""
    required = {"user_id", "video_id", "play_duration", "watch_ratio", "video_duration"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for video analysis: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot build video summaries from an empty dataset.")
    if df["user_id"].isna().any() or df["video_id"].isna().any():
        raise ValueError("user_id and video_id must not contain missing values.")
    g = df.groupby("video_id", observed=True)
    vs = g.agg(
        n_interactions=("user_id", "size"),
        n_unique_viewers=("user_id", "nunique"),
        avg_play_duration=("play_duration", "mean"),
        avg_watch_ratio=("watch_ratio", "mean"),
        median_watch_ratio=("watch_ratio", "median"),
        video_duration=("video_duration", "median"),
        n_duration_values=("video_duration", "nunique"),
    )
    vs["repeat_interactions"] = vs["n_interactions"] - vs["n_unique_viewers"]
    vs["interactions_per_viewer"] = vs["n_interactions"] / vs["n_unique_viewers"]
    vs["share_watch_ratio_gt_1"] = df["watch_ratio"].gt(1).groupby(df["video_id"]).mean()

    if not vs.index.is_unique:
        raise AssertionError("Video aggregation did not produce one row per video.")
    if int(vs["n_interactions"].sum()) != len(df):
        raise AssertionError("Per-video interaction counts do not sum to input rows.")
    if (vs["n_unique_viewers"] > vs["n_interactions"]).any():
        raise AssertionError("A video's unique-viewer count exceeds its interactions.")
    if (vs["repeat_interactions"] < 0).any() or (vs["interactions_per_viewer"] < 1).any():
        raise AssertionError("Invalid per-video repeat-view statistics.")
    return vs.reset_index()


def _get_summary(df: pd.DataFrame, ctx: C.EDAContext) -> pd.DataFrame:
    if "video_summary" not in ctx.cache:
        ctx.cache["video_summary"] = build_video_summary(df)
    return ctx.cache["video_summary"]


# --------------------------------------------------------------------------- #
# Section 2: popularity
# --------------------------------------------------------------------------- #

def run_popularity(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()
    log.info("Building per-video aggregates")
    vs = _get_summary(df, ctx)
    C.save_table(ctx, vs, "video_summary")

    n_videos = len(vs)
    n_users = int(df["user_id"].nunique())
    ctx.cache["n_users"] = n_users
    unique_pairs = int(vs["n_unique_viewers"].sum())      # = distinct (user, video) pairs
    total = int(vs["n_interactions"].sum())

    min_n = int(min(MIN_INTERACTIONS_FOR_RANKING, vs["n_interactions"].median()))
    eligible = vs[vs["n_interactions"] >= min_n]

    top_inter = vs.nlargest(TOP_N, "n_interactions")[
        ["video_id", "n_interactions", "n_unique_viewers", "interactions_per_viewer", "video_duration",
         "avg_watch_ratio", "median_watch_ratio"]]
    top_viewers = vs.nlargest(TOP_N, "n_unique_viewers")[
        ["video_id", "n_unique_viewers", "n_interactions", "video_duration", "avg_watch_ratio"]]
    top_eng = eligible.nlargest(TOP_N, "avg_watch_ratio")[
        ["video_id", "avg_watch_ratio", "median_watch_ratio", "n_interactions", "n_unique_viewers", "video_duration"]]
    C.save_table(ctx, top_inter, "top_videos_by_interactions")
    C.save_table(ctx, top_viewers, "top_videos_by_unique_viewers")
    C.save_table(ctx, top_eng, "top_videos_by_avg_watch_ratio")

    findings = {
        "n_videos": n_videos,
        "n_users": n_users,
        "total_interactions": total,
        "interactions_per_video": C.series_summary(vs["n_interactions"]),
        "unique_viewers_per_video": C.series_summary(vs["n_unique_viewers"]),
        "avg_play_duration_per_video": C.series_summary(vs["avg_play_duration"]),
        "avg_watch_ratio_per_video": C.series_summary(vs["avg_watch_ratio"]),
        "total_vs_unique": {
            "unique_user_video_pairs": unique_pairs,
            "matrix_density_pct": 100.0 * unique_pairs / (n_users * n_videos),
            "overall_repeat_share_pct": 100.0 * (total - unique_pairs) / total,
            "pearson": (
                float(vs["n_interactions"].corr(vs["n_unique_viewers"]))
                if vs["n_interactions"].nunique() > 1 and vs["n_unique_viewers"].nunique() > 1
                else None
            ),
            "spearman": C.spearman(vs["n_interactions"], vs["n_unique_viewers"]),
            # This is an unweighted mean of per-video ratios, not a global event/pair ratio.
            "mean_video_level_interactions_per_unique_viewer": float(vs["interactions_per_viewer"].mean()),
            "overall_interactions_per_unique_user_video_pair": float(total / unique_pairs) if unique_pairs else None,
            "max_interactions_per_viewer_for_a_video": float(vs["interactions_per_viewer"].max()),
            "pct_videos_without_repeat_views": 100.0 * float((vs["repeat_interactions"] == 0).mean()),
        },
        "min_interactions_for_ranking": min_n,
        "n_videos_ranked": int(len(eligible)),
        "videos_with_multiple_duration_values": int((vs["n_duration_values"] > 1).sum()),
        "top_by_interactions": top_inter.head(10).to_dict("records"),
        "top_by_unique_viewers": top_viewers.head(10).to_dict("records"),
        "top_by_engagement": top_eng.head(10).to_dict("records"),
    }
    _plot_popularity(ctx, vs, top_inter, top_eng, findings)
    return findings


def _plot_popularity(ctx, vs, top_inter, top_eng, F) -> None:
    ipv = F["interactions_per_video"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(vs["n_interactions"], bins=60, ax=axes[0], color="#4C72B0")
    axes[0].axvline(ipv["mean"], color="crimson", ls="--", label=f"mean = {ipv['mean']:,.0f}")
    axes[0].axvline(ipv["median"], color="darkgreen", ls="--", label=f"median = {ipv['median']:,.0f}")
    axes[0].set(title="Interactions per video", xlabel="Total interactions per video", ylabel="Number of videos")
    axes[0].legend()
    sns.histplot(vs["n_interactions"], bins=60, log_scale=True, ax=axes[1], color="#55A868")
    axes[1].set(title="Interactions per video (log x-axis)", xlabel="Total interactions per video (log scale)",
                ylabel="Number of videos")
    C.save_fig(ctx, fig, "video_interactions_distribution")

    # Total interactions vs unique viewers (one point per video = full data)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(vs["n_unique_viewers"], vs["n_interactions"], c=vs["interactions_per_viewer"],
                    s=10, alpha=0.6, cmap="viridis")
    lim = [0, max(vs["n_interactions"].max(), vs["n_unique_viewers"].max()) * 1.02]
    ax.plot(lim, lim, "r--", lw=1, label="y = x (no repeat views)")
    fig.colorbar(sc, ax=ax, label="Interactions per unique viewer")
    t = F["total_vs_unique"]
    ax.set(title="Total interactions vs unique viewers per video", xlabel="Unique viewers",
           ylabel="Total interactions (incl. repeat views)", xlim=(0, lim[1]), ylim=(0, lim[1]))
    mean_ratio = t["mean_video_level_interactions_per_unique_viewer"]
    rho_label = f"{t['spearman']:.3f}" if t["spearman"] is not None else "undefined"
    ax.text(0.03, 0.95,
            f"Spearman rho = {rho_label}\nmean video-level ratio = {mean_ratio:.2f}",
            transform=ax.transAxes, va="top", bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.legend(loc="lower right")
    C.save_fig(ctx, fig, "video_total_vs_unique_viewers")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top_inter["video_id"].astype(str).iloc[::-1], top_inter["n_interactions"].iloc[::-1],
            color="#4C72B0", label="Total interactions")
    ax.barh(top_inter["video_id"].astype(str).iloc[::-1], top_inter["n_unique_viewers"].iloc[::-1],
            color="#DD8452", label="Unique viewers")
    ax.set(title=f"Top {len(top_inter)} videos by total interactions", xlabel="Count", ylabel="video_id")
    ax.legend()
    C.save_fig(ctx, fig, "top_videos_by_interactions")

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top_eng["video_id"].astype(str).iloc[::-1], top_eng["avg_watch_ratio"].iloc[::-1], color="#8172B3")
    ax.axvline(1.0, color="black", ls=":", label="watch ratio = 1")
    ax.set(title=f"Top {len(top_eng)} videos by mean watch ratio "
                 f"(>= {F['min_interactions_for_ranking']} interactions)",
           xlabel="Mean watch ratio", ylabel="video_id")
    ax.legend()
    C.save_fig(ctx, fig, "top_videos_by_engagement")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(vs["avg_watch_ratio"], bins=60, ax=axes[0], color="#8172B3")
    m = F["avg_watch_ratio_per_video"]
    axes[0].axvline(m["median"], color="darkgreen", ls="--", label=f"median = {m['median']:.2f}")
    axes[0].axvline(1.0, color="black", ls=":", label="watch ratio = 1")
    axes[0].set(title="Mean watch ratio per video", xlabel="Mean watch ratio", ylabel="Number of videos")
    axes[0].legend()
    sns.histplot(vs["avg_play_duration"], bins=60, ax=axes[1], color="#C44E52")
    axes[1].set(title="Mean play duration per video", xlabel="Mean play_duration (raw units)",
                ylabel="Number of videos")
    C.save_fig(ctx, fig, "video_avg_watch_ratio_and_play_duration")


# --------------------------------------------------------------------------- #
# Section 6: long tail
# --------------------------------------------------------------------------- #

def run_long_tail(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()
    vs = _get_summary(df, ctx)
    counts = vs["n_interactions"].to_numpy(dtype="float64")
    n = len(counts)
    desc = np.sort(counts)[::-1]
    cum = np.cumsum(desc)
    total = cum[-1]

    top_share = {f"{int(f * 100)}": 100.0 * C.top_share(desc, f) for f in TOP_FRACTIONS}
    top_rows = [{"top_pct_of_videos": int(f * 100), "n_videos": int(max(1, np.ceil(f * n))),
                 "pct_of_interactions": top_share[f"{int(f * 100)}"]} for f in TOP_FRACTIONS]

    videos_for = {}
    share_rows = []
    for s in SHARE_TARGETS:
        k = int(np.searchsorted(cum, s * total, side="left") + 1)   # smallest k reaching s of all interactions
        videos_for[f"{int(s * 100)}"] = {"n_videos": k, "pct_videos": 100.0 * k / n}
        share_rows.append({"pct_of_interactions": int(s * 100), "n_videos": k, "pct_of_videos": 100.0 * k / n})
    C.save_table(ctx, pd.DataFrame(top_rows), "long_tail_top_share")
    C.save_table(ctx, pd.DataFrame(share_rows), "long_tail_videos_for_interaction_share")

    mean_c, median_c = float(counts.mean()), float(np.median(counts))
    few = {
        "mean_interactions": mean_c, "median_interactions": median_c,
        "pct_videos_below_10pct_of_mean": 100.0 * float((counts < 0.1 * mean_c).mean()),
        "pct_videos_below_50pct_of_median": 100.0 * float((counts < 0.5 * median_c).mean()),
        "pct_videos_below_mean": 100.0 * float((counts < mean_c).mean()),
        "interactions_share_of_least_popular_half_pct": 100.0 * (1 - C.top_share(desc, 0.5)),
    }

    # Head / mid / tail segmentation by cumulative interaction share (50% / next 30% / last 20%)
    k50, k80 = videos_for["50"]["n_videos"], videos_for["80"]["n_videos"]
    bounds = [("head (first 50% of interactions)", 0, k50), ("mid (next 30%)", k50, k80), ("tail (last 20%)", k80, n)]
    segments = []
    for name, a, b in bounds:
        seg = desc[a:b]
        segments.append({"segment": name, "n_videos": int(b - a), "pct_videos": 100.0 * (b - a) / n,
                         "pct_interactions": 100.0 * seg.sum() / total,
                         "mean_interactions": float(seg.mean()) if len(seg) else float("nan")})
    C.save_table(ctx, pd.DataFrame(segments), "long_tail_segments")

    p = counts / total
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(n)) if n > 1 else float("nan")
    findings = {
        "n_videos": n, "total_interactions": int(total),
        "top_share_pct": top_share, "videos_for_share": videos_for, "few_interactions": few,
        "segments": segments,
        "gini": C.gini(counts), "coefficient_of_variation": float(counts.std() / counts.mean()),
        "normalized_entropy": entropy,
        "max_to_median_ratio": float(counts.max() / np.median(counts)),
    }

    # Full popularity table for downstream phases
    pop = vs[["video_id", "n_interactions", "n_unique_viewers"]].sort_values("n_interactions", ascending=False)
    pop["rank"] = np.arange(1, n + 1)
    pop["cum_share_pct"] = 100.0 * np.cumsum(pop["n_interactions"].to_numpy()) / total
    C.save_table(ctx, pop, "popularity_ranking")
    _plot_long_tail(ctx, desc, cum, total, videos_for, top_share, segments)
    return findings


def _plot_long_tail(ctx, desc, cum, total, videos_for, top_share, segments) -> None:
    n = len(desc)
    rank = np.arange(1, n + 1)
    k50, k80 = videos_for["50"]["n_videos"], videos_for["80"]["n_videos"]

    # Sorted popularity curve (rank-frequency), log-log
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, logy in zip(axes, (False, True)):
        ax.plot(rank, desc, color="#4C72B0")
        ax.axvline(k50, color="crimson", ls="--", lw=1, label=f"50% of interactions: top {k50:,} videos")
        ax.axvline(k80, color="darkorange", ls="--", lw=1, label=f"80% of interactions: top {k80:,} videos")
        ax.set(xlabel="Video popularity rank (1 = most popular)", ylabel="Total interactions")
        if logy:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title("Sorted popularity curve (log-log)")
        else:
            ax.set_title("Sorted popularity curve")
        ax.legend(fontsize=8)
    C.save_fig(ctx, fig, "popularity_rank_curve")

    # Cumulative share (Lorenz-style) with markers
    fig, ax = plt.subplots(figsize=(7.5, 6))
    x = 100.0 * rank / n
    y = 100.0 * cum / total
    ax.plot(np.r_[0, x], np.r_[0, y], color="#4C72B0", lw=2, label="Cumulative share of interactions")
    ax.plot([0, 100], [0, 100], "k:", label="Perfectly even popularity")
    for f, v in top_share.items():
        ax.plot(float(f), v, "o", color="crimson")
        ax.annotate(f"top {f}% -> {v:.1f}%", (float(f), v), textcoords="offset points", xytext=(8, -12), fontsize=8)
    for t in (50, 80, 90):
        ax.axhline(t, color="grey", lw=0.6, ls="--")
    ax.set(title="Popularity concentration: cumulative interaction share", xlabel="Top x% of videos (ranked by popularity)",
           ylabel="% of all interactions", xlim=(0, 100), ylim=(0, 100))
    ax.legend(loc="lower right")
    C.save_fig(ctx, fig, "cumulative_interaction_share")

    # Head / mid / tail
    fig, ax = plt.subplots(figsize=(8, 5))
    seg_names = [s["segment"].split(" (")[0] for s in segments]
    xs = np.arange(len(segments))
    w = 0.38
    b1 = ax.bar(xs - w / 2, [s["pct_videos"] for s in segments], w, label="% of videos", color="#4C72B0")
    b2 = ax.bar(xs + w / 2, [s["pct_interactions"] for s in segments], w, label="% of interactions", color="#DD8452")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.set_xticks(xs, seg_names)
    ax.set(title="Head / mid / tail of video popularity", xlabel="Segment (by cumulative interaction share)", ylabel="Percent")
    ax.legend()
    C.save_fig(ctx, fig, "long_tail_segments")


def run(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    return {"videos": run_popularity(df, ctx), "long_tail": run_long_tail(df, ctx)}


if __name__ == "__main__":
    sys.exit(C.standalone_main("video", run))
