
#!/usr/bin/env python3
"""
ReelSense AI — KuaiRec big_matrix.csv cleaning pipeline.

Run from the project root:
    .\.venv\Scripts\python.exe src/data/clean_data.py

Input:
    data/raw/KuaiRec.zip/KuaiRec/KuaiRec 2.0/data/big_matrix.csv

Outputs:
    data/processed/big_matrix_cleaned.parquet
    data/processed/watch_ratio_gt10_flagged.parquet
    reports/data_cleaning_report.txt

The raw CSV is never modified.

Cleaning policy:
    - Remove only fully identical duplicate rows.
    - Keep repeated user-video interactions if their records differ.
    - Do not remove or cap watch_ratio > 1; replays can be legitimate.
    - Flag watch_ratio > 10 for investigation, but retain those rows.
    - Derive missing watch_ratio from play_duration / video_duration.
    - Reject invalid IDs, durations, timestamps, and fractional integer fields.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "KuaiRec.zip"
    / "KuaiRec"
    / "KuaiRec 2.0"
    / "data"
    / "big_matrix.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

CLEAN_OUTPUT = PROCESSED_DIR / "big_matrix_cleaned.parquet"
FLAGGED_OUTPUT = PROCESSED_DIR / "watch_ratio_gt10_flagged.parquet"
REPORT_OUTPUT = REPORT_DIR / "data_cleaning_report.txt"

EXPECTED_COLUMNS = [
    "user_id",
    "video_id",
    "play_duration",
    "video_duration",
    "time",
    "date",
    "timestamp",
    "watch_ratio",
]

REQUIRED_COLS = [
    "user_id",
    "video_id",
    "play_duration",
    "video_duration",
    "timestamp",
]

INTEGER_LIKE_COLS = [
    "user_id",
    "video_id",
    "play_duration",
    "video_duration",
    "date",
]

KEY_COLS = [
    "user_id",
    "video_id",
    "timestamp",
]

WATCH_RATIO_FLAG_THRESHOLD = 10.0
WATCH_RATIO_TOLERANCE = 0.001

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


# ============================================================
# 2. REPORT HELPERS
# ============================================================

report_lines: list[str] = []


def add(message: str = "") -> None:
    """Add a line to the cleaning report."""
    report_lines.append(str(message))


def section(title: str) -> None:
    add()
    add("=" * 78)
    add(title)
    add("=" * 78)


def format_number(value: float | int) -> str:
    return f"{value:,.0f}" if np.isfinite(value) else "N/A"


def format_percentage(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A"
    return f"{100 * numerator / denominator:.4f}%"


def write_report() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))
        file.write("\n")


# ============================================================
# 3. INPUT VALIDATION AND LOADING
# ============================================================

def validate_input_file() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"\nInput dataset not found:\n{INPUT_CSV}\n\n"
            "Check that the KuaiRec dataset is extracted at the expected path."
        )


def validate_columns(columns: list[str]) -> None:
    missing = [col for col in EXPECTED_COLUMNS if col not in columns]

    if missing:
        raise ValueError(
            "The input CSV is missing expected columns: "
            + ", ".join(missing)
        )


def load_dataset() -> tuple[pd.DataFrame, str]:
    """
    Load the CSV using optimized dtypes.

    If optimized integer loading fails because of missing values or
    integer-range limitations, retry with float64 numeric columns.
    """

    optimized_dtypes = {
        "user_id": "int32",
        "video_id": "int32",
        "play_duration": "int32",
        "video_duration": "int32",
        "date": "int32",
        "timestamp": "float64",
        "watch_ratio": "float64",
        "time": "string",
    }

    fallback_dtypes = {
        "user_id": "float64",
        "video_id": "float64",
        "play_duration": "float64",
        "video_duration": "float64",
        "date": "float64",
        "timestamp": "float64",
        "watch_ratio": "float64",
        "time": "string",
    }

    # Validate the header before loading the full dataset.
    header = pd.read_csv(INPUT_CSV, nrows=0)
    validate_columns(list(header.columns))

    try:
        df = pd.read_csv(
            INPUT_CSV,
            usecols=EXPECTED_COLUMNS,
            dtype=optimized_dtypes,
            low_memory=False,
        )
        loading_mode = "Optimized dtypes"

    except (ValueError, TypeError, OverflowError) as error:
        print("Optimized loading failed. Retrying with fallback dtypes.")
        print(f"Reason: {error}")

        df = pd.read_csv(
            INPUT_CSV,
            usecols=EXPECTED_COLUMNS,
            dtype=fallback_dtypes,
            low_memory=False,
        )
        loading_mode = "Fallback float64 numeric dtypes"

    # Keep the expected column order.
    df = df[EXPECTED_COLUMNS]

    return df, loading_mode


# ============================================================
# 4. INITIAL DATA PROFILE
# ============================================================

def profile_dataset(df: pd.DataFrame) -> None:
    section("1. INPUT DATA PROFILE")

    add(f"Rows: {len(df):,}")
    add(f"Columns: {len(df.columns)}")
    add(f"Column names: {', '.join(df.columns)}")

    add()
    add("Data types:")

    for column, dtype in df.dtypes.items():
        add(f"  {column:<20}: {dtype}")

    add()
    add("Missing values:")

    for column in EXPECTED_COLUMNS:
        count = int(df[column].isna().sum())
        add(
            f"  {column:<20}: {count:>12,} "
            f"({format_percentage(count, len(df))})"
        )


# ============================================================
# 5. EXACT DUPLICATE DETECTION
# ============================================================

def find_exact_duplicates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """
    Remove only fully identical rows.

    The key columns are used to reduce the number of rows that need
    full-row duplicate comparison. The final duplicate check uses
    every expected column, not only the key columns.
    """

    before = len(df)

    # Identify groups that have repeated user/video/timestamp keys.
    key_duplicate_mask = df.duplicated(
        subset=KEY_COLS,
        keep=False,
    )

    candidate_rows = df.loc[key_duplicate_mask]

    if candidate_rows.empty:
        return df, 0, 0

    # Only fully identical records are removed.
    exact_duplicate_mask = candidate_rows.duplicated(
        subset=EXPECTED_COLUMNS,
        keep="first",
    )

    duplicate_indices = candidate_rows.index[exact_duplicate_mask]

    cleaned = df.drop(index=duplicate_indices).copy()

    removed = before - len(cleaned)
    rows_in_duplicate_groups = len(candidate_rows)

    return cleaned, removed, rows_in_duplicate_groups


# ============================================================
# 6. INVALID DATA DETECTION
# ============================================================

def numeric_array(df: pd.DataFrame, column: str) -> np.ndarray:
    """Convert a column to float64, representing missing values as NaN."""
    return df[column].to_numpy(
        dtype="float64",
        na_value=np.nan,
    )


def flag_invalid(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int], int]:
    """
    Identify invalid records.

    Missing watch_ratio is allowed because it can be derived later.
    Missing time/date is also allowed because these are not required
    for the core interaction record.
    """

    n = len(df)

    # Missing values in required columns.
    missing_required = df[REQUIRED_COLS].isna().any(axis=1).to_numpy()

    # Numeric columns that must contain whole-number values.
    integer_invalid = np.zeros(n, dtype=bool)

    for column in INTEGER_LIKE_COLS:
        values = numeric_array(df, column)

        integer_invalid |= (
            np.isfinite(values)
            & (values != np.floor(values))
        )

    # Numeric values used in validation.
    user_id = numeric_array(df, "user_id")
    video_id = numeric_array(df, "video_id")
    play_duration = numeric_array(df, "play_duration")
    video_duration = numeric_array(df, "video_duration")
    timestamp = numeric_array(df, "timestamp")
    watch_ratio = numeric_array(df, "watch_ratio")

    # Check infinities in numeric fields.
    non_finite = np.zeros(n, dtype=bool)

    for column in [
        "user_id",
        "video_id",
        "play_duration",
        "video_duration",
        "date",
        "timestamp",
        "watch_ratio",
    ]:
        values = numeric_array(df, column)
        non_finite |= np.isinf(values)

    flags = {
        "missing_required": missing_required,
        "negative_user_id": (
            np.isfinite(user_id) & (user_id < 0)
        ),
        "negative_video_id": (
            np.isfinite(video_id) & (video_id < 0)
        ),
        "negative_play_duration": (
            np.isfinite(play_duration) & (play_duration < 0)
        ),
        "non_positive_video_duration": (
            np.isfinite(video_duration) & (video_duration <= 0)
        ),
        "negative_watch_ratio": (
            np.isfinite(watch_ratio) & (watch_ratio < 0)
        ),
        "non_finite": non_finite,
        "non_integer_values": integer_invalid,
    }

    invalid_any = np.zeros(n, dtype=bool)

    for mask in flags.values():
        invalid_any |= mask

    counts = {
        name: int(mask.sum())
        for name, mask in flags.items()
    }

    invalid_count = int(invalid_any.sum())

    return df.loc[~invalid_any].copy(), counts, invalid_count


# ============================================================
# 7. WATCH RATIO VALIDATION
# ============================================================

def validate_watch_ratio(
    df: pd.DataFrame,
) -> dict[str, float | int]:
    """
    Compare stored watch_ratio with play_duration / video_duration.

    This is a diagnostic only. The stored watch_ratio is retained.
    """

    stored = numeric_array(df, "watch_ratio")
    play = numeric_array(df, "play_duration")
    duration = numeric_array(df, "video_duration")

    calculated = np.full(len(df), np.nan, dtype="float64")

    valid = (
        np.isfinite(play)
        & np.isfinite(duration)
        & (duration > 0)
    )

    calculated[valid] = play[valid] / duration[valid]

    comparable = (
        np.isfinite(stored)
        & np.isfinite(calculated)
    )

    differences = np.abs(
        stored[comparable] - calculated[comparable]
    )

    if len(differences) == 0:
        return {
            "compared_rows": 0,
            "mean_absolute_difference": float("nan"),
            "max_absolute_difference": float("nan"),
            "above_tolerance": 0,
        }

    return {
        "compared_rows": int(len(differences)),
        "mean_absolute_difference": float(np.mean(differences)),
        "max_absolute_difference": float(np.max(differences)),
        "above_tolerance": int(
            np.sum(differences > WATCH_RATIO_TOLERANCE)
        ),
    }


def derive_missing_watch_ratio(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Derive missing watch_ratio values from play/video duration."""

    missing = df["watch_ratio"].isna()
    count = int(missing.sum())

    if count == 0:
        return df, 0

    df = df.copy()

    df.loc[missing, "watch_ratio"] = (
        df.loc[missing, "play_duration"].astype("float64")
        / df.loc[missing, "video_duration"].astype("float64")
    )

    return df, count


# ============================================================
# 8. WATCH RATIO OUTLIER FLAGGING
# ============================================================

def create_watch_ratio_flags(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """
    Create a separate file for watch_ratio > 10.

    These rows are NOT removed from the cleaned dataset.
    """

    watch_ratio = numeric_array(df, "watch_ratio")

    finite = np.isfinite(watch_ratio)

    counts = {
        "above_1": int(np.sum(finite & (watch_ratio > 1))),
        "above_2": int(np.sum(finite & (watch_ratio > 2))),
        "above_5": int(np.sum(finite & (watch_ratio > 5))),
        "above_10": int(
            np.sum(finite & (watch_ratio > WATCH_RATIO_FLAG_THRESHOLD))
        ),
        "above_100": int(np.sum(finite & (watch_ratio > 100))),
        "zero": int(np.sum(finite & (watch_ratio == 0))),
    }

    flagged = df.loc[
        finite & (watch_ratio > WATCH_RATIO_FLAG_THRESHOLD)
    ].copy()

    return flagged, counts


# ============================================================
# 9. RESTORE SAFE INTEGER DTYPES
# ============================================================

def restore_integer_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert integer-like columns to int32 only when safe.

    The explicit lower AND upper bounds prevent overflow.
    Columns containing missing or fractional values remain unchanged.
    """

    df = df.copy()

    for column in INTEGER_LIKE_COLS:
        series = pd.to_numeric(df[column], errors="coerce")

        if series.isna().any():
            continue

        values = series.to_numpy(dtype="float64")

        if not np.isfinite(values).all():
            continue

        if not np.equal(values, np.floor(values)).all():
            continue

        minimum = float(series.min())
        maximum = float(series.max())

        if minimum >= INT32_MIN and maximum <= INT32_MAX:
            df[column] = series.astype("int32")

    df["timestamp"] = pd.to_numeric(
        df["timestamp"],
        errors="raise",
    ).astype("float64")

    df["watch_ratio"] = pd.to_numeric(
        df["watch_ratio"],
        errors="raise",
    ).astype("float64")

    # Keep time as a string column.
    df["time"] = df["time"].astype("string")

    return df


# ============================================================
# 10. OUTPUT VERIFICATION
# ============================================================

def atomic_write_parquet(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write Parquet to a temporary file, then replace the destination."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_name(
        output_path.stem + ".tmp.parquet"
    )

    if temporary_path.exists():
        temporary_path.unlink()

    df.to_parquet(
        temporary_path,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    os.replace(temporary_path, output_path)


def verify_parquet(
    path: Path,
    expected_rows: int,
    expected_columns: list[str],
) -> None:
    """Verify that the written Parquet file can be read and has expected metadata."""

    if not path.exists():
        raise RuntimeError(f"Output file was not created: {path}")

    actual_rows = len(pd.read_parquet(path, columns=[]))
    actual_columns = list(
        pd.read_parquet(path).columns
    )

    if actual_rows != expected_rows:
        raise RuntimeError(
            f"Row-count verification failed for {path.name}: "
            f"expected {expected_rows:,}, got {actual_rows:,}"
        )

    if actual_columns != expected_columns:
        raise RuntimeError(
            f"Column verification failed for {path.name}."
        )


def verify_raw_unchanged(
    original_size: int,
    original_mtime_ns: int,
) -> None:
    """Confirm that the source CSV has not changed during the pipeline."""

    stat = INPUT_CSV.stat()

    if stat.st_size != original_size:
        raise RuntimeError("Raw CSV file size changed during cleaning.")

    if stat.st_mtime_ns != original_mtime_ns:
        raise RuntimeError("Raw CSV modification time changed during cleaning.")


# ============================================================
# 11. REPORT GENERATION
# ============================================================

def generate_report(
    *,
    start_time: float,
    loading_mode: str,
    raw_rows: int,
    cleaned_rows: int,
    duplicate_rows_removed: int,
    rows_in_duplicate_groups: int,
    invalid_counts: dict[str, int],
    invalid_rows_removed: int,
    ratio_validation: dict[str, float | int],
    missing_ratios_derived: int,
    watch_ratio_counts: dict[str, int | float],
    raw_size_bytes: int,
    clean_size_bytes: int,
    flagged_size_bytes: int,
    df: pd.DataFrame,
) -> None:

    elapsed = time.time() - start_time

    section("REELSENSE AI - KUAIREC BIG_MATRIX DATA CLEANING REPORT")

    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    add(f"Python version: {sys.version.split()[0]}")
    add(f"Pandas version: {pd.__version__}")
    add(f"Loading mode: {loading_mode}")

    section("1. INPUT DATA")

    add(f"Input file: {INPUT_CSV}")
    add(f"Raw rows: {raw_rows:,}")
    add(f"Raw columns: {len(EXPECTED_COLUMNS)}")
    add(f"Raw file size: {raw_size_bytes / (1024 ** 2):,.2f} MiB")

    section("2. EXACT DUPLICATE REMOVAL")

    add(f"Rows in repeated key groups: {rows_in_duplicate_groups:,}")
    add(f"Fully identical duplicate rows removed: {duplicate_rows_removed:,}")

    add(
        "  Rationale: fully identical rows are treated as duplicate records "
        "and one copy is retained."
    )
    add(
        "  This is a deduplication assumption; identical rows cannot be "
        "conclusively distinguished from separate but identically recorded "
        "events using these columns alone."
    )
    add(
        "  Rows sharing user_id, video_id and timestamp but differing in "
        "other columns are retained."
    )

    section("3. INVALID ROW DETECTION")

    for name, count in invalid_counts.items():
        add(f"{name:<32}: {count:>12,}")

    add()
    add(f"Total invalid rows removed: {invalid_rows_removed:,}")

    section("4. WATCH RATIO VALIDATION")

    add(
        f"Rows compared: "
        f"{ratio_validation['compared_rows']:,}"
    )

    add(
        "Mean absolute difference: "
        f"{ratio_validation['mean_absolute_difference']:.10f}"
    )

    add(
        "Maximum absolute difference: "
        f"{ratio_validation['max_absolute_difference']:.10f}"
    )

    add(
        f"Rows above tolerance ({WATCH_RATIO_TOLERANCE}): "
        f"{ratio_validation['above_tolerance']:,}"
    )

    add(f"Missing watch_ratio values derived: {missing_ratios_derived:,}")

    add()
    add("Watch ratio policy:")
    add("  - watch_ratio > 1 is retained because replays can be legitimate.")
    add("  - watch_ratio is not capped or clipped.")
    add("  - watch_ratio > 10 is flagged separately, not deleted.")

    section("5. WATCH RATIO DISTRIBUTION")

    for key in [
        "zero",
        "above_1",
        "above_2",
        "above_5",
        "above_10",
        "above_100",
    ]:
        count = int(watch_ratio_counts[key])

        add(
            f"{key:<20}: {count:>12,} "
            f"({format_percentage(count, cleaned_rows)})"
        )

    section("6. FINAL DATASET")

    add(f"Raw rows: {raw_rows:,}")
    add(f"Duplicate rows removed: {duplicate_rows_removed:,}")
    add(f"Invalid rows removed: {invalid_rows_removed:,}")
    add(f"Final cleaned rows: {cleaned_rows:,}")

    add()
    add(f"Unique users: {df['user_id'].nunique():,}")
    add(f"Unique videos: {df['video_id'].nunique():,}")
    add(
        f"Unique user-video pairs: "
        f"{df[['user_id', 'video_id']].drop_duplicates().shape[0]:,}"
    )

    add()
    add("Final dtypes:")

    for column, dtype in df.dtypes.items():
        add(f"  {column:<20}: {dtype}")

    section("7. OUTPUT FILES")

    add(f"Cleaned dataset: {CLEAN_OUTPUT}")
    add(f"Cleaned dataset size: {clean_size_bytes / (1024 ** 2):,.2f} MiB")

    add()
    add(f"Watch ratio flagged dataset: {FLAGGED_OUTPUT}")
    add(f"Flagged dataset size: {flagged_size_bytes / (1024 ** 2):,.2f} MiB")
    add(f"Flagged rows: {int(watch_ratio_counts['above_10']):,}")

    add()
    add(f"Cleaning report: {REPORT_OUTPUT}")

    section("8. ROW ACCOUNTING")

    accounted_rows = (
        raw_rows
        - duplicate_rows_removed
        - invalid_rows_removed
    )

    add(f"Raw rows:                         {raw_rows:>15,}")
    add(f"Less exact duplicates:            {duplicate_rows_removed:>15,}")
    add(f"Less invalid rows:                {invalid_rows_removed:>15,}")
    add(f"Expected final rows:              {accounted_rows:>15,}")
    add(f"Actual final rows:                {cleaned_rows:>15,}")
    add(
        f"Row accounting check: "
        f"{'PASSED' if accounted_rows == cleaned_rows else 'FAILED'}"
    )

    section("9. EXECUTION")

    add(f"Total execution time: {elapsed:.2f} seconds")
    add("Status: SUCCESS")


# ============================================================
# 12. MAIN PIPELINE
# ============================================================

def run() -> None:
    start_time = time.time()

    print("\n" + "=" * 65)
    print("REELSENSE AI - DATA CLEANING PIPELINE")
    print("=" * 65)

    validate_input_file()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Capture the source file signature before processing.
    raw_stat = INPUT_CSV.stat()
    original_size = raw_stat.st_size
    original_mtime_ns = raw_stat.st_mtime_ns

    print("\n[1/9] Loading dataset...")
    df, loading_mode = load_dataset()

    raw_rows = len(df)
    print(f"Loaded {raw_rows:,} rows using {loading_mode}.")

    profile_dataset(df)

    print("\n[2/9] Removing fully identical duplicate rows...")
    df, duplicate_rows_removed, rows_in_duplicate_groups = (
        find_exact_duplicates(df)
    )

    print(f"Removed {duplicate_rows_removed:,} exact duplicate rows.")
    print(f"Rows remaining: {len(df):,}")

    print("\n[3/9] Checking invalid records...")
    df, invalid_counts, invalid_rows_removed = flag_invalid(df)

    print(f"Removed {invalid_rows_removed:,} invalid rows.")
    print(f"Rows remaining: {len(df):,}")

    print("\n[4/9] Validating watch_ratio...")
    ratio_validation = validate_watch_ratio(df)

    print(
        "Rows above ratio consistency tolerance: "
        f"{ratio_validation['above_tolerance']:,}"
    )

    print("\n[5/9] Deriving missing watch_ratio values...")
    df, missing_ratios_derived = derive_missing_watch_ratio(df)

    print(f"Derived {missing_ratios_derived:,} missing watch_ratio values.")

    # Check that the derived ratio values are valid.
    if df["watch_ratio"].isna().any():
        raise RuntimeError(
            "Missing watch_ratio values remain after derivation."
        )

    if not np.isfinite(
        numeric_array(df, "watch_ratio")
    ).all():
        raise RuntimeError(
            "Non-finite watch_ratio values remain after derivation."
        )

    print("\n[6/9] Flagging watch_ratio values above 10...")
    flagged, watch_ratio_counts = create_watch_ratio_flags(df)

    print(
        f"Flagged {len(flagged):,} rows. "
        "These rows will remain in the cleaned dataset."
    )

    print("\n[7/9] Restoring safe integer dtypes...")
    df = restore_integer_dtypes(df)
    flagged = restore_integer_dtypes(flagged)

    # Ensure expected output column order.
    df = df[EXPECTED_COLUMNS]
    flagged = flagged[EXPECTED_COLUMNS]

    cleaned_rows = len(df)

    expected_rows = (
        raw_rows
        - duplicate_rows_removed
        - invalid_rows_removed
    )

    if cleaned_rows != expected_rows:
        raise RuntimeError(
            "Row accounting failed: "
            f"expected {expected_rows:,}, got {cleaned_rows:,}."
        )

    print("\n[8/9] Writing Parquet outputs...")

    atomic_write_parquet(df, CLEAN_OUTPUT)
    atomic_write_parquet(flagged, FLAGGED_OUTPUT)

    print(f"Saved cleaned dataset: {CLEAN_OUTPUT}")
    print(f"Saved flagged rows: {FLAGGED_OUTPUT}")

    print("\n[9/9] Verifying outputs...")

    verify_parquet(
        CLEAN_OUTPUT,
        cleaned_rows,
        EXPECTED_COLUMNS,
    )

    verify_parquet(
        FLAGGED_OUTPUT,
        len(flagged),
        EXPECTED_COLUMNS,
    )

    verify_raw_unchanged(
        original_size,
        original_mtime_ns,
    )

    clean_size_bytes = CLEAN_OUTPUT.stat().st_size
    flagged_size_bytes = FLAGGED_OUTPUT.stat().st_size

    generate_report(
        start_time=start_time,
        loading_mode=loading_mode,
        raw_rows=raw_rows,
        cleaned_rows=cleaned_rows,
        duplicate_rows_removed=duplicate_rows_removed,
        rows_in_duplicate_groups=rows_in_duplicate_groups,
        invalid_counts=invalid_counts,
        invalid_rows_removed=invalid_rows_removed,
        ratio_validation=ratio_validation,
        missing_ratios_derived=missing_ratios_derived,
        watch_ratio_counts=watch_ratio_counts,
        raw_size_bytes=original_size,
        clean_size_bytes=clean_size_bytes,
        flagged_size_bytes=flagged_size_bytes,
        df=df,
    )

    write_report()

    print("\n" + "=" * 65)
    print("CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nCleaned rows: {cleaned_rows:,}")
    print(f"Removed duplicates: {duplicate_rows_removed:,}")
    print(f"Removed invalid rows: {invalid_rows_removed:,}")
    print(f"Flagged watch_ratio > 10: {len(flagged):,}")

    print(f"\nReport: {REPORT_OUTPUT}")


if __name__ == "__main__":
    try:
        run()

    except Exception as error:
        print("\n" + "!" * 65)
        print("CLEANING PIPELINE FAILED")
        print("!" * 65)
        print(f"\n{type(error).__name__}: {error}")

        raise
