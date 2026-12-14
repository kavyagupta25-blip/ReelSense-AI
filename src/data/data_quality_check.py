
import pandas as pd
from pathlib import Path

# Locate dataset
data_root = Path("data/raw")
csv_files = list(data_root.rglob("big_matrix.csv"))

if not csv_files:
    raise FileNotFoundError("big_matrix.csv not found")

DATA_DIR = csv_files[0].parent

# Load interaction data
df = pd.read_csv(DATA_DIR / "big_matrix.csv")

print("=" * 60)
print("REELSENSE AI - DATA QUALITY INVESTIGATION")
print("=" * 60)

# 1. Exact duplicate records
print("\n1. EXACT DUPLICATES")
print("Duplicate rows:", df.duplicated().sum())

# 2. Repeated user-video pairs
print("\n2. REPEATED USER-VIDEO PAIRS")
print(
    "Rows belonging to repeated user-video pairs:",
    df.duplicated(subset=["user_id", "video_id"], keep=False).sum()
)

# 3. Watch ratio distribution
print("\n3. WATCH RATIO THRESHOLDS")

for threshold in [1, 2, 5, 10, 100]:
    count = (df["watch_ratio"] > threshold).sum()
    percentage = count / len(df) * 100

    print(
        f"Above {threshold}: {count:,} records "
        f"({percentage:.3f}%)"
    )

# 4. Inspect extreme watch ratios
print("\n4. TOP 10 WATCH RATIOS")

print(
    df.nlargest(10, "watch_ratio")[
        ["user_id", "video_id", "play_duration",
         "video_duration", "watch_ratio"]
    ].to_string(index=False)
)

# 5. Compare calculated and stored watch ratios
print("\n5. WATCH RATIO CONSISTENCY")

calculated_ratio = (
    df["play_duration"] / df["video_duration"]
)

difference = (
    df["watch_ratio"] - calculated_ratio
).abs()

print("Maximum absolute difference:", difference.max())
print("Mean absolute difference:", difference.mean())

print("\n" + "=" * 60)
print("INVESTIGATION COMPLETE")
print("=" * 60)
