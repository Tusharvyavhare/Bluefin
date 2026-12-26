import pandas as pd
from pathlib import Path

files = [
    Path("ml-pipeline/data/environmental_enrichment/copernicus_chlorophyll_checkpoint.csv"),
    Path("ml-pipeline/data/environmental_enrichment/copernicus_chlorophyll_regional_checkpoint.csv")
]

for path in files:
    print("\n" + "=" * 75)
    print(f"FILE: {path}")
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head().to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nNumeric column statistics:")
    print(df.select_dtypes(include="number").describe().to_string())

    print("\nDuplicate rows:", df.duplicated().sum())

print("\nCHECKPOINT INSPECTION COMPLETED")