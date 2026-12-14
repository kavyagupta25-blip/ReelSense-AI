"""
Run the complete Phase-3 EDA pipeline.

    python src/analysis/run_eda.py

Loads the cleaned Parquet ONCE (read-only), runs the user / video / engagement / temporal
analyses, writes figures + tables, builds reports/eda_report/eda_report.txt from the computed
findings, and validates that every expected output exists. A failure in one analysis is logged
and reported but does not stop the others.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

import eda_common as C
import engagement_analysis
import report_builder
import temporal_analysis
import user_analysis
import video_analysis

log = logging.getLogger("eda.run")


def file_signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns


def run_pipeline(ctx: C.EDAContext, df: pd.DataFrame | None = None) -> dict:
    t0 = time.perf_counter()
    ctx.ensure_dirs()
    sig_before = file_signature(ctx.input_path)
    if df is None:
        df = C.load_clean(ctx)

    F: dict = {"_errors": {}}
    F["overview"] = {
        "input_path": str(ctx.input_path), "file_size_mb": ctx.input_path.stat().st_size / 1024 ** 2,
        "rows": len(df), "n_users": int(df["user_id"].nunique()), "n_videos": int(df["video_id"].nunique()),
        "columns_loaded": list(df.columns), "memory_mb": float(df.memory_usage(deep=True).sum() / 1024 ** 2),
        "null_counts": {c: int(v) for c, v in df.isna().sum().items()},
    }
    log.info("Dataset: %s rows, %s users, %s videos", f"{F['overview']['rows']:,}",
             f"{F['overview']['n_users']:,}", f"{F['overview']['n_videos']:,}")
    C.get_ts_info(ctx, df)       # inspect the timestamp unit once; engagement + temporal reuse it

    steps = [
        ("users", lambda: user_analysis.run(df, ctx)),
        ("videos+long_tail", lambda: video_analysis.run(df, ctx)),
        ("watch+engagement+repeat", lambda: engagement_analysis.run(df, ctx)),
        ("temporal", lambda: temporal_analysis.run(df, ctx)),
    ]
    for name, fn in steps:
        t1 = time.perf_counter()
        log.info("=== %s ===", name)
        try:
            result = fn()
            if name == "users":
                F["users"] = result
            elif name == "videos+long_tail":
                F["videos"], F["long_tail"] = result["videos"], result["long_tail"]
            elif name == "watch+engagement+repeat":
                F["watch"], F["engagement"], F["repeat"] = result["watch"], result["engagement"], result["repeat"]
            else:
                F["temporal"] = result
            log.info("%s finished in %.1f s", name, time.perf_counter() - t1)
        except Exception as exc:  # noqa: BLE001 - keep going; report the failure
            log.error("Step '%s' FAILED: %s", name, exc)
            F["_errors"][name] = f"{type(exc).__name__}: {exc}"
            log.debug(traceback.format_exc())

    F["meta"] = {"n_figures": len(ctx.figures), "n_tables": len(ctx.tables), "sample_size": ctx.sample_size,
                 "seed": ctx.seed, "runtime_s": time.perf_counter() - t0}
    C.write_json(ctx.table_dir / "findings.json", {k: v for k, v in F.items()})
    ctx.report_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.report_path.write_text(report_builder.build_report(F), encoding="utf-8")
    log.info("Report written to %s", ctx.report_path)

    F["validation"] = validate_outputs(ctx, F, sig_before)
    return F


def validate_outputs(ctx: C.EDAContext, F: dict, sig_before) -> list[tuple[str, bool, str]]:
    """Check that outputs exist / are non-empty and the source Parquet is untouched."""
    checks: list[tuple[str, bool, str]] = []

    def add(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    add("Source Parquet unchanged (size + mtime)", file_signature(ctx.input_path) == sig_before)
    add("Report exists and is non-empty", ctx.report_path.is_file() and ctx.report_path.stat().st_size > 0, str(ctx.report_path))
    add("findings.json exists", (ctx.table_dir / "findings.json").is_file())
    missing_fig = [p.name for p in ctx.figures if not p.is_file() or p.stat().st_size < 1000]
    add(f"All {len(ctx.figures)} figures saved and non-trivial", not missing_fig, f"problems: {missing_fig}" if missing_fig else "")
    missing_tbl = [p.name for p in ctx.tables if not p.is_file() or p.stat().st_size == 0]
    add(f"All {len(ctx.tables)} tables saved and non-empty", not missing_tbl, f"problems: {missing_tbl}" if missing_tbl else "")
    for key in ("users", "videos", "long_tail", "watch", "engagement", "repeat", "temporal"):
        add(f"Analysis '{key}' completed", key in F)
    # The report must be generated from computed numbers: spot-check that row count appears
    txt = ctx.report_path.read_text(encoding="utf-8") if ctx.report_path.is_file() else ""
    add("Report contains computed row count", f"{F['overview']['rows']:,}" in txt)
    for section in ("DATASET OVERVIEW", "KEY NUMERICAL FINDINGS", "USER BEHAVIOUR", "VIDEO POPULARITY", "ENGAGEMENT",
                    "TEMPORAL", "LONG-TAIL", "RECOMMENDATION ENGINE"):
        add(f"Report section present: {section}", section in txt)
    return checks


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ReelSense AI - Phase 3 exploratory data analysis")
    p.add_argument("--input", type=Path, default=C.CLEAN_PARQUET, help="cleaned Parquet (read-only)")
    p.add_argument("--output-dir", type=Path, default=C.EDA_DIR, help="where figures/, tables/ and the report go")
    p.add_argument("--sample-size", type=int, default=500_000, help="rows sampled for scatter/box/hexbin plots")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    C.setup_logging()
    args = parse_args(argv)
    ctx = C.EDAContext(input_path=args.input, fig_dir=args.output_dir / "figures", table_dir=args.output_dir / "tables",
                       report_path=args.output_dir / "eda_report.txt", seed=args.seed, sample_size=args.sample_size)
    try:
        F = run_pipeline(ctx)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    except MemoryError:
        log.error("Out of memory - close other applications or use a machine with more RAM.")
        return 1
    except Exception:  # noqa: BLE001
        log.exception("Unexpected failure")
        return 1

    print("\n" + "=" * 70 + "\nEDA VALIDATION\n" + "=" * 70)
    for name, ok, detail in F["validation"]:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if F["_errors"]:
        print("\nAnalysis errors:")
        for k, v in F["_errors"].items():
            print(f"  - {k}: {v}")
    ok_all = all(ok for _, ok, _ in F["validation"])
    print(f"\nFigures: {len(ctx.figures)} | Tables: {len(ctx.tables)} | Report: {ctx.report_path}")
    print("RESULT:", "ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED - see above")
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())
