
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "big_matrix_cleaned.parquet"

TIMEZONE = "Asia/Shanghai"
BATCH_SIZE = 250_000

differences = []
large_mismatch_examples = []

parquet_file = pq.ParquetFile(DATA_PATH)

for batch in parquet_file.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["time", "timestamp"]
):
    df = batch.to_pandas()

    time_dt = pd.to_datetime(df["time"], errors="coerce")

    timestamp_dt = (
        pd.to_datetime(df["timestamp"], unit="s", utc=True)
        .dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
    )

    delta = (
        timestamp_dt - time_dt
    ).dt.total_seconds().abs()

    differences.append(delta.to_numpy())

    large = delta > 0.01

    if large.any() and len(large_mismatch_examples) < 20:
        sample = df.loc[large, ["time", "timestamp"]].copy()
        sample["difference_seconds"] = delta[large]
        large_mismatch_examples.extend(
            sample.head(20 - len(large_mismatch_examples))
            .to_dict("records")
        )

all_differences = np.concatenate(differences)

print("\n" + "=" * 65)
print("TIME vs TIMESTAMP PRECISION AUDIT")
print("=" * 65)

print(f"Rows checked: {len(all_differences):,}")
print(f"Maximum difference: {all_differences.max():.6f} seconds")
print(f"Mean difference: {all_differences.mean():.6f} seconds")
print(f"Median difference: {np.median(all_differences):.6f} seconds")
print(f"99th percentile: {np.percentile(all_differences, 99):.6f} seconds")

for threshold in [0.001, 0.01, 0.1, 1.0, 1.5]:
    count = int((all_differences > threshold).sum())
    print(
        f"Rows differing by more than {threshold}s: "
        f"{count:,} ({count / len(all_differences) * 100:.5f}%)"
    )

print("\nEXAMPLES WITH DIFFERENCE ABOVE 0.01 SECONDS")
for row in large_mismatch_examples:
    print(row)

print("=" * 65)
