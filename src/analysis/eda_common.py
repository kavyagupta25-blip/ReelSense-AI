"""
Shared utilities for the ReelSense AI Phase-3 exploratory data analysis (EDA).

Everything in the EDA reads the cleaned Parquet READ-ONLY. Paths are resolved from this
file's location (src/analysis/eda_common.py -> project root), so scripts work from the
project root or anywhere else, using the same convention as src/data/clean_data.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# Headless backend for scripts; leave Jupyter's inline backend alone.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_PARQUET = PROJECT_ROOT / "data" / "processed" / "big_matrix_cleaned.parquet"
EDA_DIR = PROJECT_ROOT / "reports" / "eda_report"
FIG_DIR = EDA_DIR / "figures"
TABLE_DIR = EDA_DIR / "tables"
REPORT_TXT = EDA_DIR / "eda_report.txt"

# `time` (a string column) is deliberately NOT loaded into the main frame: it is large and
# only needed for the temporal format inspection, which reads it from Parquet directly.
REQUIRED_COLUMNS = [
    "user_id", "video_id", "play_duration", "video_duration", "date", "timestamp", "watch_ratio",
]
TIMESTAMP_UNITS = {"seconds": 1.0, "milliseconds": 1e3, "microseconds": 1e6, "nanoseconds": 1e9}

log = logging.getLogger("eda.common")


# --------------------------------------------------------------------------- #
# Context
# --------------------------------------------------------------------------- #

@dataclass
class EDAContext:
    """Run configuration + bookkeeping of everything the EDA writes."""
    input_path: Path = CLEAN_PARQUET
    fig_dir: Path = FIG_DIR
    table_dir: Path = TABLE_DIR
    report_path: Path = REPORT_TXT
    seed: int = 42
    sample_size: int = 500_000       # rows used ONLY for scatter/box/hexbin plots and rank correlations
    dpi: int = 150
    cache: dict = field(default_factory=dict)
    figures: list = field(default_factory=list)
    tables: list = field(default_factory=list)

    def ensure_dirs(self) -> None:
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.table_dir.mkdir(parents=True, exist_ok=True)

    def sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reproducible random sample (fixed seed), computed once and cached."""
        if "sample" not in self.cache:
            if self.sample_size <= 0:
                raise ValueError("sample_size must be a positive integer.")
            n = min(self.sample_size, len(df))
            self.cache["sample"] = df.sample(n=n, random_state=self.seed)
            log.info("Drew a reproducible sample of %s rows (seed=%d) for plots/correlations", f"{n:,}", self.seed)
        return self.cache["sample"]


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)   # silence font/category chatter


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 100, "axes.titlesize": 12, "axes.titleweight": "bold",
                         "axes.labelsize": 10})


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_clean(ctx: EDAContext, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the cleaned Parquet (read-only) with only the requested columns."""
    import pyarrow.parquet as pq

    path = ctx.input_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {path}\nRun src/data/clean_data.py first (Phase 2)."
        )
    cols = columns or REQUIRED_COLUMNS
    available = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in cols if c not in available]
    if missing:
        raise ValueError(f"Parquet is missing expected columns {missing}. Available: {available}")
    df = pd.read_parquet(path, columns=cols)
    log.info("Loaded %s rows x %d columns from %s (%.1f MiB in memory)",
             f"{len(df):,}", df.shape[1], path.name, df.memory_usage(deep=True).sum() / 1024 ** 2)
    return df


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #

def save_fig(ctx: EDAContext, fig, name: str) -> Path:
    path = ctx.fig_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=ctx.dpi, bbox_inches="tight")
    plt.close(fig)
    ctx.figures.append(path)
    log.info("Saved figure: %s", path.name)
    return path


def save_table(ctx: EDAContext, df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = ctx.table_dir / f"{name}.csv"
    df.to_csv(path, index=index)
    ctx.tables.append(path)
    log.info("Saved table: %s (%s rows)", path.name, f"{len(df):,}")
    return path


def to_jsonable(obj):
    """Convert numpy/pandas scalars (and NaN/inf -> None) so findings can be dumped as JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(data), indent=2), encoding="utf-8")


def figures_since(ctx: EDAContext, mark: int) -> list[Path]:
    """Figures saved after `mark = len(ctx.figures)` (used by the notebook to display them)."""
    return ctx.figures[mark:]


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #

def series_summary(x) -> dict:
    """Count/mean/std/quantiles/skew for finite numeric values."""
    s = pd.to_numeric(x if isinstance(x, pd.Series) else pd.Series(x), errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if s.empty:
        return {
            "count": 0, "mean": None, "std": None, "min": None,
            "p1": None, "p5": None, "p25": None, "median": None,
            "p75": None, "p95": None, "p99": None, "max": None, "skew": None,
        }
    q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    def finite_or_none(value):
        value = float(value)
        return value if np.isfinite(value) else None
    return {
        "count": int(s.count()), "mean": finite_or_none(s.mean()), "std": finite_or_none(s.std()),
        "min": finite_or_none(s.min()), "p1": finite_or_none(q[0.01]),
        "p5": finite_or_none(q[0.05]), "p25": finite_or_none(q[0.25]),
        "median": finite_or_none(q[0.5]), "p75": finite_or_none(q[0.75]),
        "p95": finite_or_none(q[0.95]), "p99": finite_or_none(q[0.99]),
        "max": finite_or_none(s.max()), "skew": finite_or_none(s.skew()),
    }



def spearman(a, b) -> float | None:
    """Spearman rank correlation on paired finite observations (None if undefined)."""
    left = pd.to_numeric(pd.Series(np.asarray(a)), errors="coerce")
    right = pd.to_numeric(pd.Series(np.asarray(b)), errors="coerce")
    if len(left) != len(right):
        raise ValueError("Spearman inputs must have equal lengths.")
    pair = pd.DataFrame({"a": left, "b": right}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 2 or pair["a"].nunique() < 2 or pair["b"].nunique() < 2:
        return None
    r = pair["a"].corr(pair["b"], method="spearman")
    return None if pd.isna(r) else float(r)



def gini(values) -> float:
    """Gini coefficient (0 = perfectly even, 1 = all mass on one item)."""
    x = np.asarray(values, dtype="float64")
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    if np.any(x < 0):
        raise ValueError("Gini is defined here only for non-negative values.")
    x = np.sort(x)
    total = float(x.sum())
    if total == 0:
        return float("nan")
    n = len(x)
    cum = np.cumsum(x, dtype="float64")
    return float((n + 1 - 2 * cum.sum() / total) / n)



def top_share(sorted_desc: np.ndarray, fraction: float) -> float:
    """Share (0-1) held by the top fraction of non-negative values, sorted descending."""
    values = np.asarray(sorted_desc, dtype="float64")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in the interval (0, 1].")
    if values.size == 0:
        return float("nan")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("top_share requires finite, non-negative values.")
    total = float(values.sum())
    if total <= 0:
        return float("nan")
    k = max(1, int(np.ceil(fraction * len(values))))
    return float(values[:k].sum() / total)



def infer_timestamp_unit(ts: pd.Series, seed: int = 42) -> dict:
    """
    Infer Unix timestamp units only when the FULL finite range is plausible.
    The sample is retained for fractional-share diagnostics, not for unit selection.
    """
    numeric = pd.to_numeric(ts, errors="coerce")
    finite = numeric[np.isfinite(numeric.to_numpy(dtype="float64", na_value=np.nan))]
    if finite.empty:
        return {
            "dtype": str(ts.dtype), "unit": None, "divisor": None,
            "median_raw": None, "min_raw": None, "max_raw": None,
            "fractional_share": None, "finite_share": 0.0,
            "unit_validation": "no finite numeric timestamps",
        }

    lo, hi = 946_684_800.0, 4_102_444_800.0  # Unix seconds: 2000-01-01 .. 2100-01-01
    raw_min, raw_max = float(finite.min()), float(finite.max())
    all_values_finite = len(finite) == len(ts)
    matches = [
        unit for unit, divisor in TIMESTAMP_UNITS.items()
        if all_values_finite
        and lo <= raw_min / divisor <= hi
        and lo <= raw_max / divisor <= hi
    ]
    unit = matches[0] if len(matches) == 1 else None

    sample = finite.sample(n=min(len(finite), 200_000), random_state=seed)
    vals = sample.to_numpy(dtype="float64")
    return {
        "dtype": str(ts.dtype), "unit": unit, "divisor": TIMESTAMP_UNITS.get(unit),
        "median_raw": float(finite.median()), "min_raw": raw_min, "max_raw": raw_max,
        "fractional_share": float(np.mean(vals != np.floor(vals))),
        "finite_share": float(len(finite) / max(1, len(ts))),
        "all_values_finite": bool(all_values_finite),
        "unit_validation": (
            "full finite range falls within 2000-01-01..2100-01-01"
            if unit else f"full-range unit ambiguous or implausible; candidates={matches}"
        ),
    }



def get_ts_info(ctx: EDAContext, df: pd.DataFrame) -> dict:
    """Timestamp unit inference, cached on the context."""
    if "ts_info" not in ctx.cache:
        ctx.cache["ts_info"] = infer_timestamp_unit(df["timestamp"], ctx.seed)
        if ctx.cache["ts_info"]["unit"] is None:
            log.warning("Could not determine the timestamp unit from its values: %s", ctx.cache["ts_info"])
        else:
            log.info("timestamp interpreted as Unix %s (median raw value %.1f)",
                     ctx.cache["ts_info"]["unit"], ctx.cache["ts_info"]["median_raw"])
    return ctx.cache["ts_info"]


# --------------------------------------------------------------------------- #
# Standalone runner shared by the analysis modules
# --------------------------------------------------------------------------- #

def standalone_main(name: str, run_fn, argv=None) -> int:
    """Lets each analysis module run on its own: python src/analysis/<module>.py"""
    p = argparse.ArgumentParser(description=f"ReelSense EDA - {name} analysis")
    p.add_argument("--input", type=Path, default=CLEAN_PARQUET)
    p.add_argument("--sample-size", type=int, default=500_000)
    args = p.parse_args(argv)
    setup_logging()
    ctx = EDAContext(input_path=args.input, sample_size=args.sample_size)
    try:
        ctx.ensure_dirs()
        df = load_clean(ctx)
        findings = run_fn(df, ctx)
        write_json(ctx.table_dir / f"findings_{name}.json", findings)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except MemoryError:
        log.error("Out of memory - close other applications or use a machine with more RAM.")
        return 1
    except Exception:  # noqa: BLE001
        log.exception("Unexpected failure in %s analysis", name)
        return 1
    return 0
