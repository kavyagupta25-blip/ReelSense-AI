
import pandas as pd
from pathlib import Path

# Automatically locate the extracted dataset
data_root = Path("data/raw")

csv_files = list(data_root.rglob("big_matrix.csv"))

if not csv_files:
    raise FileNotFoundError("Could not find big_matrix.csv")

DATA_DIR = csv_files[0].parent

print("=" * 60)
print("REELSENSE AI - DATASET STATISTICS")
print("=" * 60)

# Load the main interaction dataset
df = pd.read_csv(DATA_DIR / "big_matrix.csv")

print("\n1. DATASET SIZE")
print("Total interactions:", len(df))

print("\n2. UNIQUE USERS")
print("Unique users:", df["user_id"].nunique())

print("\n3. UNIQUE VIDEOS")
print("Unique videos:", df["video_id"].nunique())

print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\n5. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n6. WATCH RATIO STATISTICS")
print(df["watch_ratio"].describe())

print("\n7. PLAY DURATION STATISTICS")
print(df["play_duration"].describe())

print("\n8. VIDEO DURATION STATISTICS")
print(df["video_duration"].describe())

print("\n9. FIRST FIVE INTERACTIONS")
print(df.head())

print("\n" + "=" * 60)
print("STATISTICS COMPLETE")
print("=" * 60)
