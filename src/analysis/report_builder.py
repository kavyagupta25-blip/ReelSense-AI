
"""
Builds reports/eda_report/eda_report.txt from the findings dictionaries
produced by the analysis modules.

Every number is read from computed findings. Interpretations are generated
by rules that compare computed values against thresholds.
"""

from __future__ import annotations

from datetime import datetime


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #

def _i(x):
    return "n/a" if x is None else f"{int(round(x)):,}"


def _f(x, d=2):
    return "n/a" if x is None else f"{x:,.{d}f}"


def _p(x, d=2):
    return "n/a" if x is None else f"{x:,.{d}f}%"


def _get(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _strength(rho):
    if rho is None:
        return "undefined"

    a = abs(rho)

    word = (
        "negligible" if a < 0.1
        else "weak" if a < 0.3
        else "moderate" if a < 0.5
        else "strong"
    )

    sign = "positive" if rho > 0 else "negative"

    return f"{word} {sign}" if word != "negligible" else "negligible"


def _summ_line(name, s, d=2):
    return (
        f"  {name:<34} mean {_f(s['mean'], d)} | "
        f"median {_f(s['median'], d)} | "
        f"std {_f(s['std'], d)} | "
        f"min {_f(s['min'], d)} | "
        f"p95 {_f(s['p95'], d)} | "
        f"max {_f(s['max'], d)}"
    )


def _calendar_day_mean(F):
    """Calculate mean interactions across all calendar days."""
    total = _get(F, "overview", "rows")
    days = _get(F, "temporal", "span", "n_calendar_days")

    if total is None or not days:
        return None

    return total / days


# --------------------------------------------------------------------------- #
# Section 1: Dataset overview
# --------------------------------------------------------------------------- #

def _overview(F, out):
    o = F.get("overview", {})

    out.append("1. DATASET OVERVIEW")
    out.append("-" * 78)

    out.append(
        f"  Source file          : {o.get('input_path')} "
        f"({_f(o.get('file_size_mb'), 1)} MiB, read-only)"
    )

    out.append(f"  Interactions (rows)  : {_i(o.get('rows'))}")
    out.append(f"  Unique users         : {_i(o.get('n_users'))}")
    out.append(f"  Unique videos        : {_i(o.get('n_videos'))}")

    out.append(
        f"  Columns analysed     : "
        f"{', '.join(o.get('columns_loaded', []))} "
        "(+ `time`, inspected separately)"
    )

    out.append(
        f"  Missing values       : "
        f"{_i(sum((o.get('null_counts') or {}).values()))} "
        "across analysed columns"
    )

    out.append(f"  In-memory size       : {_f(o.get('memory_mb'), 1)} MiB")

    tv = _get(F, "videos", "total_vs_unique")

    if tv:
        out.append(
            f"  Distinct (user,video) pairs : "
            f"{_i(tv['unique_user_video_pairs'])} "
            f"=> interaction-matrix density "
            f"{_p(tv['matrix_density_pct'], 2)} "
            "(computed from counts; no dense matrix was built)"
        )

    sp = _get(F, "temporal", "span")

    if sp:
        out.append(
            f"  Time span            : {sp['first_day']} to {sp['last_day']} "
            f"({sp['n_days_with_data']} days with data of "
            f"{sp['n_calendar_days']} calendar days)"
        )

    out.append(
        "  Cleaning status      : Phase-2 output used as-is; "
        "no rows were removed, capped or modified in this phase."
    )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 2: Key numerical findings
# --------------------------------------------------------------------------- #

def _key_numbers(F, out):
    out.append("2. KEY NUMERICAL FINDINGS")
    out.append("-" * 78)

    u, v, lt, w, r, t = (
        F.get(k, {})
        for k in ("users", "videos", "long_tail", "watch", "repeat", "temporal")
    )

    if u:
        s = u["interactions_per_user"]

        out.append(
            f"  - Interactions per user: mean {_f(s['mean'], 1)}, "
            f"median {_f(s['median'], 1)}, "
            f"range {_i(s['min'])} - {_i(s['max'])}."
        )

    if v:
        s = v["interactions_per_video"]

        out.append(
            f"  - Interactions per video: mean {_f(s['mean'], 1)}, "
            f"median {_f(s['median'], 1)}, "
            f"range {_i(s['min'])} - {_i(s['max'])}."
        )

    if w:
        wr = w["stats"]["watch_ratio"]

        out.append(
            f"  - watch_ratio: mean {_f(wr['mean'], 4)}, "
            f"median {_f(wr['median'], 4)}, "
            f"max {_f(wr['max'], 2)}; "
            f"{_p(w['categories']['pct_strictly_above_1'])} "
            "of interactions have watch_ratio > 1."
        )

        pd_ = w["stats"]["play_duration"]

        out.append(
            f"  - play_duration (raw units): "
            f"mean {_f(pd_['mean'], 1)}, "
            f"median {_f(pd_['median'], 1)}."
        )

    if r:
        out.append(
            f"  - Repeat views: {_p(r['repeat_share_pct'])} "
            "of interactions are a repeat of a (user, video) pair "
            "already seen; "
            f"{_p(r['pct_pairs_viewed_more_than_once'])} "
            "of pairs were watched more than once."
        )

    if lt:
        ts = lt["top_share_pct"]

        out.append(
            "  - Popularity concentration: top 1% / 5% / 10% / 20% "
            f"of videos generate {_p(ts.get('1'))} / "
            f"{_p(ts.get('5'))} / {_p(ts.get('10'))} / "
            f"{_p(ts.get('20'))} of interactions "
            f"(Gini {_f(lt['gini'], 3)})."
        )

    if t:
        d = t["daily"]
        span = t["span"]

        out.append(
            f"  - Daily volume: active-day mean {_i(d['mean'])} "
            f"interactions/day across {_i(span['n_days_with_data'])} "
            f"active days; calendar-day mean "
            f"{_i(_calendar_day_mean(F))} across "
            f"{_i(span['n_calendar_days'])} calendar days."
        )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 3: User behaviour
# --------------------------------------------------------------------------- #

def _users(F, out):
    u = F.get("users")

    out.append("3. USER BEHAVIOUR FINDINGS")
    out.append("-" * 78)

    if not u:
        out.append("  [analysis not available - see error log in section 9]\n")
        return

    out.append(_summ_line("Interactions per user", u["interactions_per_user"], 1))
    out.append(_summ_line("Unique videos per user", u["unique_videos_per_user"], 1))
    out.append(_summ_line("Avg play_duration per user", u["avg_play_duration_per_user"], 1))
    out.append(_summ_line("Avg watch_ratio per user", u["avg_watch_ratio_per_user"], 3))

    out.append(
        f"  Activity inequality: Gini {_f(u['gini_user_activity'], 3)}; "
        f"top 1% of users = {_p(100 * u['top_1pct_users_share'])}, "
        f"top 10% = {_p(100 * u['top_10pct_users_share'])} "
        "of interactions."
    )

    al = u["activity_levels"]

    out.append(
        f"  Activity levels (low < {_f(al['low_factor'], 1)}x median = "
        f"{_f(al['low_threshold'], 0)}; high > "
        f"{_f(al['high_factor'], 1)}x median = "
        f"{_f(al['high_threshold'], 0)} interactions):"
    )

    for row in al["table"]:
        out.append(
            f"    {row['activity_level']:<7}: "
            f"{_i(row['n_users']):>6} users "
            f"({_p(row['pct_users'])}), "
            f"{_p(row['pct_interactions'])} of interactions, "
            f"mean watch_ratio {_f(row['avg_watch_ratio'], 3)}"
        )

    out.append(
        f"  Activity vs engagement: Spearman rho = "
        f"{_f(u['spearman_activity_vs_avg_watch_ratio'], 3)} "
        f"({_strength(u['spearman_activity_vs_avg_watch_ratio'])})."
    )

    out.append(
        "  Most active users (user_id: interactions):  " +
        ", ".join(
            f"{int(x['user_id'])}: {_i(x['n_interactions'])}"
            for x in u["top_users"][:5]
        )
    )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 4: Video popularity
# --------------------------------------------------------------------------- #

def _videos(F, out):
    v = F.get("videos")

    out.append("4. VIDEO POPULARITY FINDINGS")
    out.append("-" * 78)

    if not v:
        out.append("  [analysis not available - see error log in section 9]\n")
        return

    out.append(_summ_line("Total interactions per video", v["interactions_per_video"], 1))
    out.append(_summ_line("Unique viewers per video", v["unique_viewers_per_video"], 1))
    out.append(_summ_line("Avg play_duration per video", v["avg_play_duration_per_video"], 1))
    out.append(_summ_line("Avg watch_ratio per video", v["avg_watch_ratio_per_video"], 3))

    tv = v["total_vs_unique"]

    out.append("  Total interactions vs unique viewers (kept distinct throughout):")

    out.append(
        f"    - {_i(v['total_interactions'])} interactions correspond "
        f"to only {_i(tv['unique_user_video_pairs'])} distinct "
        f"(user, video) pairs; "
        f"{_p(tv['overall_repeat_share_pct'])} of interactions are repeat views."
    )

    out.append(
        f"    - Mean interactions per unique viewer: "
        f"{_f(tv['mean_interactions_per_viewer'], 3)} "
        f"(max {_f(tv['max_interactions_per_viewer'], 2)}); "
        f"{_p(tv['pct_videos_without_repeat_views'])} "
        "of videos have no repeat views."
    )

    out.append(
        f"    - Correlation of the two counts across videos: "
        f"Pearson {_f(tv['pearson'], 3)}, "
        f"Spearman {_f(tv['spearman'], 3)}."
    )

    if v.get("videos_with_multiple_duration_values"):
        out.append(
            f"    - NOTE: {_i(v['videos_with_multiple_duration_values'])} "
            "videos have more than one distinct video_duration value "
            "(median is used in per-video tables)."
        )

    out.append(
        "  Most popular videos by total interactions "
        "(video_id: interactions / unique viewers):"
    )

    for x in v["top_by_interactions"][:5]:
        out.append(
            f"    {int(x['video_id']):>7}: "
            f"{_i(x['n_interactions'])} / {_i(x['n_unique_viewers'])}"
        )

    out.append(
        f"  Most engaging videos by mean watch_ratio "
        f"(>= {v['min_interactions_for_ranking']} interactions; "
        f"{_i(v['n_videos_ranked'])} videos eligible):"
    )

    for x in v["top_by_engagement"][:5]:
        out.append(
            f"    {int(x['video_id']):>7}: "
            f"mean ratio {_f(x['avg_watch_ratio'], 3)} "
            f"(median {_f(x['median_watch_ratio'], 3)}, "
            f"{_i(x['n_interactions'])} interactions, "
            f"duration {_i(x['video_duration'])})"
        )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 5: Watch behaviour and engagement
# --------------------------------------------------------------------------- #

def _engagement(F, out):
    w, e, r = F.get("watch"), F.get("engagement"), F.get("repeat")

    out.append("5. WATCH BEHAVIOUR AND ENGAGEMENT FINDINGS")
    out.append("-" * 78)

    if w:
        st = w["stats"]

        out.append(_summ_line("watch_ratio (all rows)", st["watch_ratio"], 4))
        out.append(_summ_line("play_duration (raw units)", st["play_duration"], 1))
        out.append(_summ_line("video_duration (raw units)", st["video_duration"], 1))

        wr = st["watch_ratio"]

        out.append(
            f"  watch_ratio skewness {_f(wr['skew'], 2)}; "
            f"mean {_f(wr['mean'], 3)} vs median {_f(wr['median'], 3)}."
        )

        c = w["categories"]

        out.append(
            f"  Below / about / above 1 (tolerance +-{c['tolerance']:g}): "
            f"{_i(c['below_1'])} ({_p(c['pct_below_1'])}) / "
            f"{_i(c['near_1'])} ({_p(c['pct_near_1'])}) / "
            f"{_i(c['above_1'])} ({_p(c['pct_above_1'])}); "
            f"exactly 1.0: {_i(c['exactly_1'])}; "
            f"exactly 0: {_i(c['zero'])}."
        )

        out.append("  Extreme watch ratios (flagged only; NOT removed or capped):")

        for threshold, x in w["extreme"]["thresholds"].items():
            out.append(
                f"    > {threshold:<4}: {_i(x['count']):>12} "
                f"rows ({_p(x['pct'], 4)})"
            )

        pr = w["extreme"]["profile"]

        if pr.get("rows"):
            out.append(
                f"    Profile of watch_ratio > {pr['threshold']}: "
                f"{_i(pr['rows'])} rows, {_i(pr['users'])} users, "
                f"{_i(pr['videos'])} videos; median video_duration "
                f"{_i(pr['median_video_duration'])} "
                f"(all rows: {_i(pr['overall_median_video_duration'])}); "
                f"{_p(pr['pct_with_video_duration_in_bottom_10pct'], 1)} "
                "are on videos in the shortest 10%; top-10 videos hold "
                f"{_p(pr['top10_videos_share_of_extremes_pct'], 1)} of them."
            )

        pv = w["play_vs_video"]

        out.append(
            f"  play_duration vs video_duration: "
            f"Pearson {_f(pv['pearson'], 3)}, "
            f"Spearman {_f(pv['spearman'], 3)} "
            f"(sample of {_i(pv['sample_size'])}); "
            f"play_duration exceeds video_duration in "
            f"{_p(pv['share_play_exceeds_video_pct'])} of rows, "
            f"and is under half of it in "
            f"{_p(pv['share_play_below_half_video_pct'])}."
        )

    if e:
        vd = e["video_duration_vs_watch_ratio"]
        pdw = e["play_duration_vs_watch_ratio"]

        out.append(
            f"  Video duration vs watch_ratio: "
            f"Spearman {_f(vd['spearman_sample'], 3)} "
            f"({_strength(vd['spearman_sample'])})."
        )

        tb = vd["table"]

        if tb:
            out.append(
                f"    Median watch_ratio by video-duration decile: "
                f"shortest decile {_f(tb[0]['median'], 3)} -> "
                f"longest decile {_f(tb[-1]['median'], 3)} "
                f"(means {_f(tb[0]['mean'], 3)} -> "
                f"{_f(tb[-1]['mean'], 3)})."
            )

        out.append(
            f"  Play duration vs watch_ratio: "
            f"Spearman {_f(pdw['spearman_sample'], 3)} "
            f"({_strength(pdw['spearman_sample'])}); "
            "partly mechanical, because "
            "watch_ratio = play_duration / video_duration."
        )

        pe = e["popularity_vs_engagement"]

        out.append(
            f"  Video popularity vs mean engagement: "
            f"Spearman {_f(pe['spearman_interactions_vs_avg_watch_ratio'], 3)} "
            f"({_strength(pe['spearman_interactions_vs_avg_watch_ratio'])}); "
            f"duration-adjusted: "
            f"{_f(pe['spearman_interactions_vs_adj_engagement'], 3)}; "
            f"smoothed duration-adjusted: "
            f"{_f(pe.get('spearman_interactions_vs_smoothed_adj_engagement'), 3)}."
        )

        out.append(
            "  Mean video watch_ratio by popularity quartile: " +
            "; ".join(
                f"{str(q['popularity_quartile']).split(' ')[0]} "
                f"{_f(q['mean_avg_watch_ratio'], 3)}"
                for q in pe["quartile_table"]
            )
        )

        th = pe["thresholds"]

        eligible_min = th.get(
            "eligible_min_interactions",
            th.get("min_interactions_for_low_views_group", 0)
        )

        out.append(
            f"  Reliable-video population: "
            f"{_i(th.get('eligible_video_count', 0))} videos "
            f"with at least {_i(eligible_min)} interactions. "
            "Engagement groups use duration-adjusted scores with shrinkage."
        )

        prior = pe.get(
            "prior_mean_adjusted_engagement",
            th.get("prior_mean_adjusted_engagement", 1.0)
        )

        prior_method = pe.get(
            "prior_method",
            th.get("prior_method", "Fixed neutral baseline")
        )

        prior_strength = th.get("shrinkage_prior_strength", 50)

        out.append(
            f"  Shrinkage method: {prior_method}; "
            f"prior baseline = {_f(prior, 3)}; "
            f"prior strength = {_i(prior_strength)}."
        )

        out.append(
            "  Interpretation: shrinkage pulls estimates from videos "
            "with fewer interactions toward the prior baseline. "
            "This is a ranking heuristic, not a fitted Bayesian model."
        )

        out.append(
            f"  High-popularity, low adjusted-engagement videos "
            f"(>= {_f(th.get('popular_min_interactions_p75_eligible', th.get('popular_min_interactions_p75', 0)), 0)} "
            f"interactions; smoothed adjusted score <= "
            f"{_f(th.get('low_engagement_max_smoothed_adjusted_p25', th.get('low_engagement_max_avg_ratio_p25', 0)), 3)}): "
            f"{_i(pe['n_high_interactions_low_engagement'])}."
        )

        for x in pe["examples_high_interactions_low_engagement"][:3]:
            out.append(
                f"      video {int(x['video_id'])}: "
                f"{_i(x['n_interactions'])} interactions, "
                f"mean ratio {_f(x['avg_watch_ratio'], 3)}, "
                f"duration {_i(x['video_duration'])}"
            )

        out.append(
            f"  Lower-popularity, high adjusted-engagement videos "
            f"(<= {_f(th.get('unpopular_max_interactions_p25_eligible', th.get('unpopular_max_interactions_p25', 0)), 0)} "
            f"interactions; smoothed adjusted score >= "
            f"{_f(th.get('high_engagement_min_smoothed_adjusted_p75', th.get('high_engagement_min_avg_ratio_p75', 0)), 3)}): "
            f"{_i(pe['n_low_views_high_engagement'])}."
        )

        for x in pe["examples_low_views_high_engagement"][:3]:
            out.append(
                f"      video {int(x['video_id'])}: "
                f"{_i(x['n_interactions'])} interactions, "
                f"mean ratio {_f(x['avg_watch_ratio'], 3)}, "
                f"smoothed adjusted score "
                f"{_f(x.get('smoothed_adj_engagement'), 3)}, "
                f"duration {_i(x['video_duration'])}"
            )

    if r:
        out.append("  Repeat viewing:")

        out.append(
            f"    {_i(r['unique_pairs'])} distinct (user, video) pairs; "
            f"mean {_f(r['mean_views_per_pair'], 3)} views per pair "
            f"(max {_i(r['max_views_per_pair'])})."
        )

        out.append(
            "    Interactions by number of times the same video was "
            "watched by the same user: " +
            "; ".join(
                f"{x['views_of_same_video']}x "
                f"{_p(x['pct_of_interactions'], 1)}"
                for x in r["distribution"]
            )
        )

        out.append(
            "    Mean watch_ratio by view number: " +
            "; ".join(
                f"{x['view_number']} {_f(x['mean'], 3)}"
                for x in r["watch_ratio_by_view_number"]
            )
        )

        if r.get("adjacent_same_pair_timestamp_ties", 0):
            out.append(
                f"    NOTE: {_i(r['adjacent_same_pair_timestamp_ties'])} "
                "adjacent same-pair events share an identical timestamp; "
                "their within-timestamp order is ambiguous."
            )

        if (
            r["mean_watch_ratio_single_view_pairs"] is not None
            and r["mean_watch_ratio_repeated_pairs"] is not None
        ):
            out.append(
                f"    Mean watch_ratio: pairs seen once "
                f"{_f(r['mean_watch_ratio_single_view_pairs'], 3)} "
                f"vs pairs seen repeatedly "
                f"{_f(r['mean_watch_ratio_repeated_pairs'], 3)}."
            )

        g = r.get("gap_between_repeat_views")

        if g:
            out.append(
                f"    Time between consecutive views of the same pair: "
                f"median {_f(g['median'] / 3600, 2)} h; "
                f"{_p(g['share_within_1h_pct'], 1)} within 1 h, "
                f"{_p(g['share_within_1d_pct'], 1)} within 1 day, "
                f"{_p(g['share_within_7d_pct'], 1)} within 7 days."
            )

    if not (w or e or r):
        out.append("  [analysis not available - see error log in section 9]")

    out.append("")


# --------------------------------------------------------------------------- #
# Section 6: Temporal findings
# --------------------------------------------------------------------------- #

def _temporal(F, out):
    t = F.get("temporal")

    out.append("6. TEMPORAL FINDINGS")
    out.append("-" * 78)

    if not t:
        out.append("  [analysis not available - see error log in section 9]\n")
        return

    f = t["formats"]
    ts = f["timestamp"]

    out.append("  Format inspection (done before any conversion):")

    out.append(
        f"    timestamp: dtype {ts['dtype']}, "
        f"raw range {_f(ts['min_raw'], 3)} .. {_f(ts['max_raw'], 3)}, "
        f"median {_f(ts['median_raw'], 3)} "
        f"=> interpreted as Unix {ts['unit'] or 'UNKNOWN unit'}; "
        f"{_p(100 * ts['fractional_share'], 1)} of sampled values "
        "carry a fractional part."
    )

    d = f["date"]

    out.append(
        f"    date     : dtype {d['dtype']}, "
        f"{d['n_unique']} distinct values, {d['min']} .. {d['max']}; "
        f"{_p(100 * d['valid_yyyymmdd_share_of_unique_values'], 1)} "
        "parse as yyyymmdd."
    )

    tm = f["time"]

    if tm.get("available"):
        out.append(
            f"    time     : string, e.g. {tm['example_values'][:2]}; "
            f"{_p(100 * tm['parse_success_share'], 1)} parse as datetimes."
        )

    out.append(f"    Consistency: {f['tz_note']}.")

    if f.get("date_matches_time_share") is not None:
        out.append(
            f"    `date` agrees with the date part of `time` in "
            f"{_p(100 * f['date_matches_time_share'], 2)} and with "
            "the local date derived from `timestamp` in "
            f"{_p(100 * f['date_matches_timestamp_local_share'], 2)} "
            "of sampled rows."
        )

    out.append(f"    Canonical temporal source: {f['date_source']}.")

    if f.get("date_timestamp_mismatch_count_sample") is not None:
        out.append(
            f"    `date` vs canonical timestamp date mismatches: "
            f"{f['date_timestamp_mismatch_count_sample']} / "
            f"{f.get('date_timestamp_comparison_sample_size', 0)} "
            "sampled rows. `date` is retained as a validation field; "
            "daily and hourly aggregates use the same timestamp-derived clock."
        )

    sp = t["span"]
    d = t["daily"]

    out.append(
        f"  Span: {sp['first_day']} .. {sp['last_day']}; "
        f"{sp['n_days_with_data']} days with data, "
        f"{sp['n_missing_days']} calendar day(s) without data"
        + (
            f" ({', '.join(sp['missing_days'][:5])})"
            if sp["missing_days"] else ""
        )
        + "."
    )

    out.append(
        f"  Daily interactions: active-day mean {_i(d['mean'])}, "
        f"calendar-day mean {_i(_calendar_day_mean(F))}, "
        f"median {_i(d['median'])}, min {_i(d['min'])}, "
        f"max {_i(d['max'])}, "
        f"coefficient of variation {_f(d['cv'], 3)}."
    )

    out.append(
        "  Peak days: " +
        ", ".join(
            f"{x['date']} ({_i(x['interactions'])})"
            for x in d["peak_days"]
        ) +
        " | lowest days: " +
        ", ".join(
            f"{x['date']} ({_i(x['interactions'])})"
            for x in d["lowest_days"]
        )
    )

    out.append(
        f"  Volume change: linear trend "
        f"{_f(d['trend_slope_per_day'], 1)} interactions/day "
        f"({_p(d['trend_pct_of_mean_per_day'], 3)} of the mean per day); "
        f"first week mean {_i(d['first_week_mean'])} -> "
        f"last week mean {_i(d['last_week_mean'])} "
        f"({_p(d['pct_change_first_to_last_week'], 1)}); "
        f"first half {_i(d['first_half_mean'])} -> "
        f"second half {_i(d['second_half_mean'])} "
        f"({_p(d['pct_change_between_halves'], 1)})."
    )

    first_mean = d["first_week_mean"]
    last_mean = d["last_week_mean"]

    if (
        first_mean is not None
        and last_mean is not None
        and last_mean > 0
        and first_mean < 0.1 * last_mean
    ):
        out.append(
            "  INTERPRETATION WARNING: first-to-last week percentage "
            "growth is highly sensitive to the unusually small "
            "first-week baseline. Do not interpret it as direct evidence "
            "of user growth or sustained platform growth."
        )

    if d["n_anomalous_days"]:
        out.append(
            f"  Unusual days (robust |z| > 3.5): "
            f"{d['n_anomalous_days']} - " +
            ", ".join(
                f"{x['date']} ({_i(x['interactions'])})"
                for x in d["anomalous_days"][:5]
            )
        )
    else:
        out.append("  Unusual days (robust |z| > 3.5): none.")

    dau = t["daily_active_users"]

    out.append(
        f"  Daily active users: mean {_i(dau['mean'])} "
        f"(min {_i(dau['min'])}, max {_i(dau['max'])}); "
        f"{_f(dau['mean_interactions_per_active_user_per_day'], 1)} "
        "interactions per active user per day on average."
    )

    wk = [
        x for x in t["weekday"]
        if x["mean_daily_interactions"] is not None
        and x["mean_daily_interactions"] == x["mean_daily_interactions"]
    ]

    if wk:
        hi = max(wk, key=lambda x: x["mean_daily_interactions"])
        lo = min(wk, key=lambda x: x["mean_daily_interactions"])

        out.append(
            f"  Busiest weekday: {hi['weekday']} "
            f"({_i(hi['mean_daily_interactions'])}/day); "
            f"quietest: {lo['weekday']} "
            f"({_i(lo['mean_daily_interactions'])}/day)."
        )

    h = t.get("hourly")

    if h:
        out.append(
            f"  Hour of day ({h['timezone_note']}): peak hours " +
            ", ".join(
                f"{x['hour']:02d}:00 ({_p(x['share_pct'], 1)})"
                for x in h["peak_hours"]
            ) +
            f"; busiest 3-hour window {h['peak_3h_window']} "
            f"holds {_p(h['peak_3h_share_pct'], 1)} of interactions; "
            f"quietest hour {h['quietest_hour']:02d}:00 "
            f"({_p(h['quietest_hour_share_pct'], 1)})."
        )

    ua = t["user_activity"]
    a = ua["active_days_per_user"]

    out.append(
        f"  User activity over time: users are active on a median of "
        f"{_f(a['median'], 0)} days "
        f"(mean {_f(a['mean'], 1)}, min {_f(a['min'], 0)}, "
        f"max {_f(a['max'], 0)}); "
        f"{_p(ua['share_users_active_over_half_of_days_pct'], 1)} "
        "are active on more than half of the days and "
        f"{_p(ua['share_users_active_every_day_pct'], 1)} "
        "on every day; "
        f"{_p(ua['pct_users_first_seen_on_first_day'], 1)} "
        "of users already appear on the first day."
    )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 7: Long-tail findings
# --------------------------------------------------------------------------- #

def _long_tail(F, out):
    lt = F.get("long_tail")

    out.append("7. LONG-TAIL FINDINGS")
    out.append("-" * 78)

    if not lt:
        out.append("  [analysis not available - see error log in section 9]\n")
        return

    out.append(
        "  Share of all interactions generated by the most popular videos:"
    )

    for k, v in lt["top_share_pct"].items():
        out.append(f"    top {k:>2}% of videos -> {_p(v)} of interactions")

    out.append("  Number of videos needed to reach a share of all interactions:")

    for k, v in lt["videos_for_share"].items():
        out.append(
            f"    {k}% of interactions <- {_i(v['n_videos'])} videos "
            f"({_p(v['pct_videos'])} of all videos)"
        )

    fe = lt["few_interactions"]

    out.append(
        f"  Videos with relatively few interactions "
        f"(mean {_f(fe['mean_interactions'], 1)}, "
        f"median {_f(fe['median_interactions'], 1)}): "
        f"{_p(fe['pct_videos_below_10pct_of_mean'])} have < 10% "
        f"of the mean; "
        f"{_p(fe['pct_videos_below_50pct_of_median'])} have < 50% "
        f"of the median; "
        f"{_p(fe['pct_videos_below_mean'])} are below the mean. "
        "The least popular half of videos generates "
        f"{_p(fe['interactions_share_of_least_popular_half_pct'])} "
        "of interactions."
    )

    out.append("  Head / mid / tail segments (by cumulative interaction share):")

    for s in lt["segments"]:
        out.append(
            f"    {s['segment']:<34}: "
            f"{_i(s['n_videos']):>6} videos "
            f"({_p(s['pct_videos'])}), "
            f"{_p(s['pct_interactions'])} of interactions, "
            f"mean {_f(s['mean_interactions'], 1)} per video"
        )

    out.append(
        f"  Concentration measures: Gini {_f(lt['gini'], 3)}, "
        f"coefficient of variation "
        f"{_f(lt['coefficient_of_variation'], 3)}, "
        f"normalised entropy {_f(lt['normalized_entropy'], 3)} "
        f"(1 = perfectly even), "
        f"max/median {_f(lt['max_to_median_ratio'], 2)}x."
    )

    out.append("")


# --------------------------------------------------------------------------- #
# Section 8: Recommendation-engine observations
# --------------------------------------------------------------------------- #

def recommendation_observations(F) -> list[str]:
    """Rule-based design observations derived from computed findings."""

    obs: list[str] = []

    u, v, lt, w, e, r, t = (
        F.get(k)
        for k in (
            "users", "videos", "long_tail",
            "watch", "engagement", "repeat", "temporal"
        )
    )

    tv = _get(v, "total_vs_unique")

    if tv:
        density = tv["matrix_density_pct"]

        obs.append(
            f"INTERACTION MATRIX: observed density is {_p(density, 2)}. "
            "The user-item matrix is sparse, so use memory-efficient "
            "sparse structures rather than constructing a dense matrix. "
            "The observed interactions still provide meaningful "
            "collaborative-filtering signal."
        )

    if lt:
        t20 = lt["top_share_pct"].get("20")

        level = (
            "highly concentrated" if t20 >= 60
            else "moderately concentrated" if t20 >= 35
            else "relatively flat"
        )

        advice = (
            "a popularity baseline will be strong and popularity bias "
            "must be monitored (consider debiasing and long-tail coverage metrics)"
            if t20 >= 60
            else "popularity matters but does not dominate; evaluate both "
            "accuracy and catalogue coverage"
            if t20 >= 35
            else "a pure popularity baseline is comparatively weak, "
            "so personalisation has room to add value"
        )

        obs.append(
            f"POPULARITY: the top 20% of videos hold {_p(t20)} "
            f"of interactions ({level}; Gini {_f(lt['gini'], 3)}) - "
            f"{advice}."
        )

        fe = lt["few_interactions"]
        tail = fe["pct_videos_below_10pct_of_mean"]

        obs.append(
            f"LONG TAIL: {_p(tail)} of videos have under 10% "
            "of the mean interaction count and the least popular half "
            f"produces {_p(fe['interactions_share_of_least_popular_half_pct'])} "
            "of interactions. " +
            (
                "A substantial tail of low-data items exists; "
                "it will need content-based or popularity-smoothed signals."
                if tail >= 10
                else "Very few videos are truly data-starved in this matrix, "
                "but the head/mid/tail imbalance still matters for exposure "
                "and coverage."
            )
        )

    if u:
        s = u["interactions_per_user"]

        obs.append(
            f"USERS: every user has at least {_i(s['min'])} interactions "
            f"(median {_i(s['median'])}, max {_i(s['max'])}; "
            f"Gini {_f(u['gini_user_activity'], 3)}). " +
            (
                "There are no near-empty histories in this matrix, "
                "so user-level cold start is absent within this dataset; "
                "new real-world users still need a separate strategy."
                if s["min"] >= 20
                else "Some users have very short histories and need "
                "a fallback strategy."
            )
        )

    if w:
        wr = w["stats"]["watch_ratio"]
        pct = w["categories"]["pct_strictly_above_1"]

        skew_note = (
            "right-skewed"
            if wr["mean"] > wr["median"] * 1.1
            else "roughly symmetric"
        )

        obs.append(
            f"FEEDBACK SIGNAL: watch_ratio is {skew_note} "
            f"(mean {_f(wr['mean'], 3)}, "
            f"median {_f(wr['median'], 3)}, "
            f"skew {_f(wr['skew'], 1)}) and "
            f"{_p(pct)} of interactions exceed 1 "
            f"(max {_f(wr['max'], 1)}). "
            "Implicit-feedback targets should be built from a robust "
            "transform (e.g. log, percentile or per-video normalisation) "
            "at model-building time rather than from the raw ratio; "
            "the raw data is left untouched here."
        )

        pr = w["extreme"]["profile"]

        if pr.get("rows"):
            obs.append(
                f"EXTREME VALUES: {_i(pr['rows'])} rows exceed "
                f"{pr['threshold']}x; "
                f"{_p(pr['pct_with_video_duration_in_bottom_10pct'], 1)} "
                "of them sit on the shortest 10% of videos. "
                "Decide in modelling how to treat them "
                "(e.g. winsorise only the training target, "
                "never the stored data)."
            )

    if e:
        rho = e["video_duration_vs_watch_ratio"]["spearman_sample"]

        if rho is not None:
            s_ = (
                "a strong duration bias" if abs(rho) >= 0.3
                else "a moderate duration bias" if abs(rho) >= 0.1
                else "little monotonic duration bias"
            )

            obs.append(
                f"DURATION BIAS: video_duration vs watch_ratio "
                f"Spearman rho = {_f(rho, 3)} ({s_}). " +
                (
                    "Engagement should be normalised by duration "
                    "(e.g. percentile within duration bucket) before "
                    "being used as a label or for ranking videos."
                    if abs(rho) >= 0.1
                    else "Duration normalisation is optional but still "
                    "worth testing."
                )
            )

        pe = e["popularity_vs_engagement"]
        rp = pe["spearman_interactions_vs_avg_watch_ratio"]

        if rp is not None:
            obs.append(
                f"POPULARITY vs ENGAGEMENT: Spearman rho = "
                f"{_f(rp, 3)} ({_strength(rp)}). " +
                (
                    "Popularity and engagement carry largely independent "
                    "information, so both should be features; popularity "
                    "alone is not a proxy for quality."
                    if abs(rp) < 0.3
                    else "Popularity and engagement are linked, so "
                    "engagement-weighted popularity should be compared "
                    "with plain counts."
                )
            )

        obs.append(
            f"HIDDEN GEMS: {_i(pe['n_low_views_high_engagement'])} "
            "low-exposure, high-engagement videos and "
            f"{_i(pe['n_high_interactions_low_engagement'])} "
            "popular-but-low-engagement videos were identified; "
            "use these groups to test re-ranking / exploration."
        )

    if r:
        obs.append(
            f"REPEAT VIEWS: {_p(r['repeat_share_pct'])} of interactions "
            "repeat a (user, video) pair "
            f"(max {_i(r['max_views_per_pair'])} views of one video). "
            "Define explicitly whether the model predicts a pair-level "
            "aggregate or individual views, and never count interactions "
            "as unique viewers."
        )

        a = r["mean_watch_ratio_single_view_pairs"]
        b = r["mean_watch_ratio_repeated_pairs"]

        if a is not None and b is not None:
            obs.append(
                f"REPLAY SIGNAL: pairs watched repeatedly have mean "
                f"watch_ratio {_f(b, 3)} vs {_f(a, 3)} for pairs seen once - "
                "repeat count and watch_ratio are both candidate "
                "preference signals."
            )

    if t:
        d = t["daily"]

        obs.append(
            f"TIME: data spans {t['span']['n_calendar_days']} "
            f"calendar days from {t['span']['first_day']} "
            f"to {t['span']['last_day']}, with interactions on "
            f"{t['span']['n_days_with_data']} days. "
            f"First-to-last observed-week interaction change is "
            f"{_p(d['pct_change_first_to_last_week'], 1)}, but this "
            "percentage is sensitive to the unusually small first-week "
            "baseline and must not be interpreted as direct user growth. "
            "Daily and hourly features use one canonical "
            "timestamp-derived clock. Use a chronological "
            "train/validation/test split (not a random split) "
            "to avoid leakage and measure drift honestly."
        )

        h = t.get("hourly")

        if h:
            obs.append(
                f"CONTEXT: the busiest 3-hour window "
                f"({h['peak_3h_window']}) holds "
                f"{_p(h['peak_3h_share_pct'], 1)} of interactions; "
                "hour-of-day and weekday are usable context features."
            )

    return obs


def _observations(F, out):
    out.append(
        "8. IMPORTANT OBSERVATIONS FOR DESIGNING THE RECOMMENDATION ENGINE"
    )

    out.append("-" * 78)

    for i, line in enumerate(recommendation_observations(F), 1):
        out.append(f"  {i:>2}. {line}")

    out.append("")


# --------------------------------------------------------------------------- #
# Section 9: Errors and run notes
# --------------------------------------------------------------------------- #

def _errors(F, out):
    meta = F.get("meta", {})

    out.append("9. RUN NOTES, ERRORS AND INCOMPLETE ANALYSES")
    out.append("-" * 78)

    errs = F.get("_errors", {})

    if errs:
        for k, v in errs.items():
            out.append(f"  ERROR in {k}: {v}")
    else:
        out.append("  No analysis step failed.")

    out.append(
        f"  Figures written : {meta.get('n_figures', 'n/a')} "
        "(reports/eda_report/figures/)"
    )

    out.append(
        f"  Tables written  : {meta.get('n_tables', 'n/a')} "
        "(reports/eda_report/tables/)"
    )

    out.append(
        "  Sampling        : scatter/box/hexbin plots and rank "
        "correlations use a reproducible random sample of "
        f"{_i(meta.get('sample_size'))} rows "
        f"(seed {meta.get('seed')}); all counts, groupbys, "
        "histograms, deciles and long-tail numbers use the full dataset."
    )

    out.append(
        "  Units           : play_duration and video_duration "
        "are reported in the dataset's raw units."
    )

    out.append(f"  Runtime         : {_f(meta.get('runtime_s'), 1)} s")

    out.append("")


# --------------------------------------------------------------------------- #
# Main report builder
# --------------------------------------------------------------------------- #

def build_report(F: dict) -> str:
    out: list[str] = []

    out.append("=" * 78)
    out.append("REELSENSE AI - PHASE 3: EXPLORATORY DATA ANALYSIS REPORT")
    out.append(
        f"Generated: {datetime.now().isoformat(timespec='seconds')}"
    )
    out.append("=" * 78)
    out.append("")

    sections = (
        _overview,
        _key_numbers,
        _users,
        _videos,
        _engagement,
        _temporal,
        _long_tail,
        _observations,
        _errors,
    )

    for section in sections:
        section(F, out)

    return "\n".join(out)
