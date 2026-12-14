
import pandas as pd
from pathlib import Path

# Location of our extracted KuaiRec CSV files
DATA_DIR = Path(
    "data/raw/KuaiRec.zip/KuaiRec/KuaiRec 2.0/data"
)

# Dataset files to inspect
files = [
    "big_matrix.csv",
    "small_matrix.csv",
    "user_features.csv",
    "item_daily_features.csv",
    "item_categories.csv",
    "social_network.csv",
    "kuairec_caption_category.csv"
]

print("=" * 60)
print("REELSENSE AI - DATASET INSPECTION")
print("=" * 60)

for filename in files:

    file_path = DATA_DIR / filename

    print(f"\n\nFILE: {filename}")
    print("-" * 60)

    if not file_path.exists():
        print("File not found!")
        continue

    try:
        # Read only five rows initially
        df = pd.read_csv(file_path, nrows=5)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nFirst five rows:")
        print(df.to_string(index=False))

    except Exception as e:
        print("Error:", e)

print("\n\nDATASET INSPECTION COMPLETE!")
