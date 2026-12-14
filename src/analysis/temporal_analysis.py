"""
Temporal analysis (EDA section 5).

Step 1 inspects the real values and formats of `timestamp`, `date` and `time` (which Unix unit
is the timestamp in, which timezone does `time` use, do `date` and `time` agree?) before any
conversion. Step 2 builds daily / hourly / user-activity views from what was verified.

Run on its own from the project root:   python src/analysis/temporal_analysis.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import seaborn as sns

import eda_common as C

log = logging.getLogger("eda.temporal")

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FORMAT_SAMPLE_ROWS = 200_000
DATE_VALID_SHARE = 0.99          # share of `date` values that must parse as yyyymmdd to be trusted


# --------------------------------------------------------------------------- #
# Step 1: inspect formats
# --------------------------------------------------------------------------- #

 
def inspect_time_columns(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    """Validate timestamp/time agreement before selecting a canonical day source."""
    if df.empty:
        raise ValueError("Cannot inspect temporal columns in an empty dataset.")

    ts_info = C.get_ts_info(ctx, df)
    info = {"timestamp": ts_info}

    d = df["date"]
    unique_dates = pd.Series(d.dropna().unique())
    parsed_unique = pd.to_datetime(
        unique_dates.astype(str), format="%Y%m%d", errors="coerce"
    )
    date_valid_share = float(parsed_unique.notna().mean()) if len(unique_dates) else 0.0
    info["date"] = {
        "dtype": str(d.dtype),
        "n_unique": int(len(unique_dates)),
        "min": str(d.min()),
        "max": str(d.max()),
        "valid_yyyymmdd_share_of_unique_values": date_valid_share,
    }

    info["time"] = {"available": False}
    offset_seconds = None
    tz_note = "No verified timezone offset; stored date is used if valid."
    date_vs_time = None
    date_vs_ts = None
    time_timestamp_consistency = None
    timestamp_clock_validated = False

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(ctx.input_path)
        if "time" not in parquet.schema_arrow.names:
            raise ValueError("The Parquet file has no `time` column.")

        table = pq.read_table(ctx.input_path, columns=["time"])
        n = table.num_rows
        if n != len(df):
            raise ValueError("Time column row count does not match dataframe.")
        if n == 0:
            raise ValueError("Time column is empty.")

        k = min(n, FORMAT_SAMPLE_ROWS)
        rng = np.random.default_rng(ctx.seed)
        indices = np.sort(rng.choice(n, size=k, replace=False))
        time_strings = pd.Series(
            table.column("time").take(pa.array(indices)).to_pylist()
        )
        del table

        parsed_time = pd.to_datetime(time_strings, errors="coerce")
        valid_time = parsed_time.notna()
        parse_share = float(valid_time.mean())
        info["time"] = {
            "available": True,
            "dtype_in_parquet": "string",
            "parse_success_share": parse_share,
            "example_values": time_strings.head(3).tolist(),
        }

        sample_rows = pd.DataFrame({
            "time": time_strings.head(10).to_numpy(),
            "date": df["date"].iloc[indices[:10]].to_numpy(),
            "timestamp": df["timestamp"].iloc[indices[:10]].to_numpy(),
        })
        C.save_table(ctx, sample_rows, "temporal_format_samples")

        if ts_info["divisor"] is not None and valid_time.any():
            timestamp_seconds = (
                df["timestamp"].iloc[indices].to_numpy(dtype="float64")
                / ts_info["divisor"]
            )
            timestamp_utc = pd.Series(
                pd.to_datetime(timestamp_seconds, unit="s", errors="coerce")
            )
            valid_pair = valid_time.to_numpy() & timestamp_utc.notna().to_numpy()

            if valid_pair.any():
                delta = (
                    parsed_time.reset_index(drop=True)[valid_pair]
                    - timestamp_utc.reset_index(drop=True)[valid_pair]
                ).dt.total_seconds()
                median_offset = float(delta.median())
                # The source uses a conventional quarter-hour timezone offset.
                rounded_offset = int(round(median_offset / 900.0) * 900)
                residual = np.abs(delta.to_numpy(dtype="float64") - rounded_offset)
                time_timestamp_consistency = float(np.mean(residual <= 1.0))
                timestamp_clock_validated = (
                    parse_share >= 0.99
                    and time_timestamp_consistency >= 0.99
                )
                if timestamp_clock_validated:
                    offset_seconds = rounded_offset
                    tz_note = (
                        f"`time` agrees with Unix timestamp at UTC"
                        f"{offset_seconds / 3600:+.2f}h "
                        f"({time_timestamp_consistency * 100:.2f}% within 1 second)."
                    )
                else:
                    tz_note = (
                        "Timestamp/time agreement did not meet validation threshold; "
                        "no timezone offset was assumed."
                    )

                sampled_stored_dates = (
                    df["date"].iloc[indices].reset_index(drop=True)
                )
                parsed_reset = parsed_time.reset_index(drop=True)
                local_reset = (
                    timestamp_utc.reset_index(drop=True)
                    + pd.to_timedelta(rounded_offset, unit="s")
                )
                valid_dates = valid_pair & parsed_reset.notna().to_numpy()
                if valid_dates.any():
                    def yyyymmdd(values):
                        return (
                            values.dt.year * 10000
                            + values.dt.month * 100
                            + values.dt.day
                        ).to_numpy()

                    stored = pd.to_numeric(
                        sampled_stored_dates, errors="coerce"
                    ).to_numpy()
                    date_vs_time = float(np.mean(
                        yyyymmdd(parsed_reset[valid_dates]) == stored[valid_dates]
                    ))
                    date_vs_ts = float(np.mean(
                        yyyymmdd(local_reset[valid_dates]) == stored[valid_dates]
                    ))

                info["time"].update({
                    "median_offset_vs_utc_seconds": median_offset,
                    "rounded_timezone_offset_seconds": rounded_offset,
                    "offset_consistent_share_within_1_second": time_timestamp_consistency,
                    "timestamp_clock_validated": timestamp_clock_validated,
                    "sampled_date_matches_time_share": date_vs_time,
                    "sampled_date_matches_timestamp_local_share": date_vs_ts,
                })
            else:
                info["time"]["timestamp_comparison"] = "No valid paired time/timestamp rows."
        else:
            info["time"]["timestamp_comparison"] = (
                "Timestamp unit unknown or time values could not be parsed."
            )

    except Exception as exc:
        log.warning("Could not fully inspect the `time` column: %s", exc)
        info["time"]["error"] = str(exc)

    info["tz_offset_seconds"] = offset_seconds
    info["tz_note"] = tz_note
    info["date_matches_time_share"] = date_vs_time
    info["date_matches_timestamp_local_share"] = date_vs_ts
    info["time_timestamp_consistency"] = time_timestamp_consistency
    info["timestamp_clock_validated"] = timestamp_clock_validated

    if ts_info["divisor"] is not None and timestamp_clock_validated:
        info["date_source"] = "timestamp (converted; validated against time)"
        info["date_source_reason"] = (
            "The full timestamp range has a plausible Unix unit and sampled time values "
            "agree with the timestamp at a stable timezone offset."
        )
    elif date_valid_share >= DATE_VALID_SHARE:
        info["date_source"] = "date column"
        info["date_source_reason"] = (
            "Timestamp/time validation was unavailable or failed; using the stored date "
            "column because at least 99% of its unique values parse as YYYYMMDD."
        )
    else:
        info["date_source"] = "none"
        info["date_source_reason"] = (
            "Neither timestamp/time nor the stored date column passed validation."
        )

    return info


# --------------------------------------------------------------------------- #
# Step 2: analysis
# --------------------------------------------------------------------------- #

def run(df: pd.DataFrame, ctx: C.EDAContext) -> dict:
    ctx.ensure_dirs()
    C.apply_style()
    F: dict = {}
    fmt = inspect_time_columns(df, ctx)
    F["formats"] = fmt
    div = fmt["timestamp"]["divisor"]
    offset = fmt["tz_offset_seconds"]
    timestamp_source = fmt["date_source"].startswith("timestamp")
    log.info("Temporal formats: timestamp unit=%s, tz offset=%s, day source=%s",
             fmt["timestamp"]["unit"],
             f"{offset / 3600:+.2f}h" if offset is not None else "unverified",
             fmt["date_source"])

    # Never use a timestamp merely because its numeric unit looks plausible:
    # it must also have passed the time-column/timezone consistency check.
    epoch = pd.Timestamp("1970-01-01")
    if timestamp_source:
        secs = df["timestamp"].to_numpy(dtype="float64") / div + offset
        day_key = pd.Series(np.floor(secs / 86400).astype(np.int64), index=df.index)
        del secs
        to_dt = lambda values: pd.DatetimeIndex(epoch + pd.to_timedelta(np.asarray(values), unit="D"))
    elif fmt["date_source"] == "date column":
        parsed_dates = pd.to_datetime(
            df["date"].astype(str), format="%Y%m%d", errors="coerce"
        )
        if parsed_dates.isna().any():
            raise ValueError("Stored date fallback contains unparseable rows.")
        day_key = ((parsed_dates - epoch).dt.days).astype("int64")
        to_dt = lambda values: pd.DatetimeIndex(epoch + pd.to_timedelta(np.asarray(values), unit="D"))
    else:
        raise ValueError("Neither `date` nor `timestamp` passed validation; temporal analysis cannot run.")

    # ---- daily volume ----------------------------------------------------------
    daily = (df.groupby(day_key)
               .agg(n_interactions=("user_id", "size"), active_users=("user_id", "nunique"),
                    active_videos=("video_id", "nunique"), avg_watch_ratio=("watch_ratio", "mean")))
    daily.index = to_dt(daily.index.to_numpy())
    daily.index.name = "date"
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    daily.index.name = "date"
    missing_days = daily.index[daily["n_interactions"].isna()]
    daily["interactions_per_active_user"] = daily["n_interactions"] / daily["active_users"]
    daily["rolling7_interactions"] = daily["n_interactions"].rolling(7, min_periods=4).mean()
    daily["weekday"] = daily.index.dayofweek.map(dict(enumerate(WEEKDAYS)))
    C.save_table(ctx, daily.reset_index(), "daily_summary")

    obs = daily.dropna(subset=["n_interactions"])
    y = obs["n_interactions"].to_numpy(dtype="float64")
    x = (obs.index - obs.index[0]).days.to_numpy(dtype="float64")
    slope = float(np.polyfit(x, y, 1)[0]) if len(obs) >= 3 else None
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)) * 1.4826)
    z = (y - med) / mad if mad > 0 else np.zeros_like(y)
    anomalies = obs.loc[np.abs(z) > 3.5, "n_interactions"]
    half = len(obs) // 2
    first_7_observed_days, last_7_observed_days = float(y[:7].mean()), float(y[-7:].mean())
    h1, h2 = float(y[:half].mean()) if half else None, float(y[half:].mean()) if half else None

    wk = (obs.groupby(obs.index.dayofweek)["n_interactions"].agg(["mean", "count"]).reindex(range(7)))
    wk.index = WEEKDAYS
    wk = wk.rename(columns={"mean": "mean_daily_interactions", "count": "n_days"}).reset_index(names="weekday")
    C.save_table(ctx, wk, "weekday_summary")

    F["span"] = {"first_day": str(obs.index.min().date()), "last_day": str(obs.index.max().date()),
                 "n_calendar_days": int(len(daily)), "n_days_with_data": int(len(obs)),
                 "missing_days": [str(d.date()) for d in missing_days[:20]], "n_missing_days": int(len(missing_days)),
                 "canonical_clock": fmt["date_source"]}
    F["daily"] = {
        "mean": float(y.mean()), "median": med, "min": float(y.min()), "max": float(y.max()),
        "cv": float(y.std() / y.mean()),
        "peak_days": [{"date": str(i.date()), "interactions": int(v)} for i, v in obs["n_interactions"].nlargest(3).items()],
        "lowest_days": [{"date": str(i.date()), "interactions": int(v)} for i, v in obs["n_interactions"].nsmallest(3).items()],
        "trend_slope_per_day": slope,
        "trend_pct_of_mean_per_day": (100.0 * slope / y.mean()) if slope is not None else None,
        "first_7_observed_days_mean": first_7_observed_days,
        "last_7_observed_days_mean": last_7_observed_days,
        "pct_change_first_to_last_7_observed_days": (
            100.0 * (last_7_observed_days - first_7_observed_days) / first_7_observed_days
            if first_7_observed_days else None
        ),
        "first_half_mean": h1, "second_half_mean": h2,
        "pct_change_between_halves": 100.0 * (h2 - h1) / h1 if h1 else None,
        "anomalous_days": [{"date": str(i.date()), "interactions": int(v)} for i, v in anomalies.head(10).items()],
        "n_anomalous_days": int(len(anomalies)),
        "max_abs_consecutive_calendar_day_change_pct": (
            float(daily["n_interactions"].pct_change(fill_method=None).abs().max() * 100)
            if daily["n_interactions"].notna().sum() >= 2 else None
        ),
        "trend_note": (
            "First/last seven observed data days are compared, not necessarily calendar weeks. "
            "Half-period comparisons also split observed data days. Missing calendar dates are "
            "left missing and are not treated as zero activity; anomalous days may reflect "
            "collection coverage or ramp-up changes rather than user-behaviour changes."
        ),
    }
    F["daily_active_users"] = {
        "mean": float(obs["active_users"].mean()), "min": float(obs["active_users"].min()),
        "max": float(obs["active_users"].max()),
        "mean_interactions_per_active_user_per_day": float(obs["interactions_per_active_user"].mean()),
    }
    F["weekday"] = wk.to_dict("records")

    # ---- user activity over time -----------------------------------------------
    active_days = day_key.groupby(df["user_id"]).nunique()
    first_day = day_key.groupby(df["user_id"]).min()
    new_users = (pd.Series(to_dt(first_day.to_numpy())).value_counts().sort_index())
    new_users = new_users.reindex(full_idx, fill_value=0)
    F["user_activity"] = {
        "active_days_per_user": C.series_summary(active_days),
        "share_users_active_over_half_of_days_pct": 100.0 * float((active_days > len(obs) / 2).mean()),
        "share_users_active_every_day_pct": 100.0 * float((active_days >= len(obs)).mean()),
        "pct_users_first_seen_on_first_day": 100.0 * float(new_users.iloc[0] / new_users.sum()),
        "n_users": int(len(active_days)),
        "new_user_definition": (
            "Users are first-seen within this dataset's observation window; this does not "
            "identify true platform registration or acquisition dates."
        ),
    }
    C.save_table(ctx, pd.DataFrame({"date": full_idx, "new_users": new_users.to_numpy(),
                                    "cumulative_users": new_users.cumsum().to_numpy()}), "users_first_seen_per_day")

    # ---- hour of day / weekday x hour -------------------------------------------
    F["hourly"] = None
    heat = hourly = None
    if timestamp_source:
        secs = df["timestamp"].to_numpy(dtype="float64") / div + offset
        hours_abs = np.floor(secs / 3600).astype(np.int64)
        del secs
        hour = hours_abs % 24
        weekday = ((hours_abs // 24) + 3) % 7          # 1970-01-01 was a Thursday (Mon = 0)
        del hours_abs
        hourly = np.bincount(hour, minlength=24)
        heat = np.bincount(weekday * 24 + hour, minlength=168).reshape(7, 24).astype("float64")
        del hour, weekday
        occ = obs.index.dayofweek.value_counts().reindex(range(7)).to_numpy(dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            heat_avg = heat / occ[:, None]
        sums3 = hourly + np.roll(hourly, -1) + np.roll(hourly, -2)
        start = int(np.argmax(sums3))
        top_hours = np.argsort(hourly)[::-1][:3]
        F["hourly"] = {
            "timezone_note": tz_label(offset),
            "counts": hourly.astype(int).tolist(),
            "peak_hours": [{"hour": int(h), "share_pct": 100.0 * float(hourly[h] / hourly.sum())} for h in top_hours],
            "peak_3h_window": f"{start:02d}:00-{(start + 3) % 24:02d}:00",
            "peak_3h_share_pct": 100.0 * float(sums3[start] / hourly.sum()),
            "quietest_hour": int(np.argmin(hourly)),
            "quietest_hour_share_pct": 100.0 * float(hourly.min() / hourly.sum()),
        }
        C.save_table(ctx, pd.DataFrame({"hour": range(24), "interactions": hourly}), "hourly_activity")
        hm = pd.DataFrame(heat_avg, index=WEEKDAYS, columns=[f"{h:02d}" for h in range(24)])
        C.save_table(ctx, hm.reset_index(names="weekday"), "weekday_hour_avg_interactions")
        heat = heat_avg
    else:
        log.warning("No validated timestamp/timezone source: skipping hour-of-day analysis")

    _plots(ctx, daily, obs, wk, active_days, new_users, hourly, heat, F)
    return F


def tz_label(offset_seconds: int | None) -> str:
    if offset_seconds is None:
        return "Timezone unverified"
    return f"UTC{offset_seconds / 3600:+.2f}h (validated against the `time` column)"


def _plots(ctx, daily, obs, wk, active_days, new_users, hourly, heat, F) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(daily.index, daily["n_interactions"], "o-", ms=3, lw=1, color="#8C9EC8", label="daily interactions")
    ax.plot(daily.index, daily["rolling7_interactions"], lw=2.5, color="#C44E52", label="7-day rolling mean")
    for d in daily.index[daily["n_interactions"].isna()]:
        ax.axvline(d, color="orange", alpha=0.5, lw=1)
    if daily["n_interactions"].isna().any():
        ax.plot([], [], color="orange", label="day with no data")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set(title="Daily interaction counts", xlabel="Date", ylabel="Interactions per day")
    ax.legend()
    fig.autofmt_xdate()
    C.save_fig(ctx, fig, "daily_interactions")

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    axes[0].plot(daily.index, daily["active_users"], "o-", ms=3, color="#4C72B0")
    axes[0].set(title="Daily active users", ylabel="Distinct users per day")
    axes[1].plot(daily.index, daily["interactions_per_active_user"], "o-", ms=3, color="#55A868")
    axes[1].set(title="Interactions per active user per day", xlabel="Date", ylabel="Interactions / active user")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.autofmt_xdate()
    C.save_fig(ctx, fig, "daily_active_users")

    if hourly is not None:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        colors = ["#C44E52" if h in {p["hour"] for p in F["hourly"]["peak_hours"]} else "#4C72B0" for h in range(24)]
        ax.bar(range(24), 100.0 * hourly / hourly.sum(), color=colors)
        ax.set_xticks(range(24))
        ax.set(title=f"Share of interactions by hour of day ({F['hourly']['timezone_note']})",
               xlabel="Hour of day", ylabel="% of all interactions")
        C.save_fig(ctx, fig, "hourly_activity")

        fig, ax = plt.subplots(figsize=(12, 4.6))
        sns.heatmap(pd.DataFrame(heat, index=WEEKDAYS, columns=range(24)), cmap="viridis", ax=ax,
                    cbar_kws={"label": "Mean interactions per calendar day-of-week occurrence"})
        ax.set(title="Activity heatmap: weekday x hour", xlabel="Hour of day", ylabel="Weekday")
        C.save_fig(ctx, fig, "weekday_hour_heatmap")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(wk["weekday"], wk["mean_daily_interactions"], color="#4C72B0")
    ax.bar_label(bars, fmt="{:,.0f}", padding=2, fontsize=8)
    ax.set(title="Mean daily interactions by weekday", xlabel="Weekday", ylabel="Mean interactions per day")
    C.save_fig(ctx, fig, "weekday_activity")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(active_days, bins=min(40, max(5, int(active_days.max()))), ax=axes[0], color="#8172B3")
    axes[0].set(title="Number of active days per user", xlabel=f"Active days (out of {len(obs)} days with data)",
                ylabel="Number of users")
    axes[1].plot(new_users.index, new_users.cumsum(), color="#55A868", lw=2)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[1].set(title="Cumulative number of users seen", xlabel="Date", ylabel="Users first active on or before date")
    fig.autofmt_xdate()
    C.save_fig(ctx, fig, "user_activity_over_time")


if __name__ == "__main__":
    sys.exit(C.standalone_main("temporal", run))
