import pandas as pd

original_path = (
    "ml-pipeline/data/environmental_enrichment/"
    "copernicus_chlorophyll_checkpoint.csv"
)

regional_path = (
    "ml-pipeline/data/environmental_enrichment/"
    "copernicus_chlorophyll_regional_checkpoint.csv"
)

original = pd.read_csv(original_path)
regional = pd.read_csv(regional_path)

def normalize(df):
    df = df.copy()

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        utc=True,
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    df["latitude_key"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    ).round(6)

    df["longitude_key"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    ).round(6)

    return df

original = normalize(original)
regional = normalize(regional)

keys = [
    "latitude_key",
    "longitude_key",
    "observation_date"
]

original_keys = set(map(tuple, original[keys].values))
regional_keys = set(map(tuple, regional[keys].values))

overlap = original_keys & regional_keys

print("=" * 70)
print("BLUEFIN CHECKPOINT COMPARISON")
print("=" * 70)

print("\nRECORD COUNTS")
print("Original checkpoint:", len(original))
print("Regional checkpoint:", len(regional))

print("\nUNIQUE TARGET COUNTS")
print("Original:", len(original_keys))
print("Regional:", len(regional_keys))
print("Overlapping targets:", len(overlap))
print("Original-only targets:", len(original_keys - regional_keys))
print("Regional-only targets:", len(regional_keys - original_keys))

# Compare overlapping values
merged = original.merge(
    regional,
    on=keys,
    suffixes=("_original", "_regional")
)

print("\nVALUE COMPARISON")
print("Matched rows:", len(merged))

both_valid = (
    merged["chlorophyll_a_original"].notna()
    & merged["chlorophyll_a_regional"].notna()
)

print("Both values valid:", both_valid.sum())

if both_valid.any():
    difference = (
        merged.loc[both_valid, "chlorophyll_a_original"]
        - merged.loc[both_valid, "chlorophyll_a_regional"]
    ).abs()

    print("Identical values:", (difference < 1e-8).sum())
    print("Different values:", (difference >= 1e-8).sum())
    print("Maximum difference:", difference.max())

print("\nCHECKPOINT COMPARISON COMPLETED")