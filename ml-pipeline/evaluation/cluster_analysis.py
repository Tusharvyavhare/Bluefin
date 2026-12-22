from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_environmental_clusters.csv"
)

OUTPUT_FILE = (
    ROOT / "ml-pipeline" / "data"
    / "bluefin_cluster_analysis.csv"
)

df = pd.read_csv(INPUT_FILE)

print("\n========== BLUEFIN CLUSTER ANALYSIS ==========\n")

# Environmental characteristics
summary = df.groupby("environmental_cluster").agg(
    observations=("observation_id", "count"),
    average_sst=("sea_surface_temperature", "mean"),
    minimum_sst=("sea_surface_temperature", "min"),
    maximum_sst=("sea_surface_temperature", "max"),
    average_chlorophyll=("chlorophyll_a", "mean"),
    minimum_chlorophyll=("chlorophyll_a", "min"),
    maximum_chlorophyll=("chlorophyll_a", "max")
).round(4)

print("ENVIRONMENTAL SUMMARY:")
print(summary)

print("\nSPECIES DISTRIBUTION:")
species = pd.crosstab(
    df["environmental_cluster"],
    df["scientific_name"]
)

print(species)

print("\nSPECIES PERCENTAGES WITHIN EACH CLUSTER:")
print((species.div(species.sum(axis=1), axis=0) * 100).round(2))

summary.to_csv(OUTPUT_FILE)

print("\nSaved:", OUTPUT_FILE)

print("\n==============================================")