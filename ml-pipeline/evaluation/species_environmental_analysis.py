from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_clusters.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "visualizations"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== SPECIES ENVIRONMENTAL ANALYSIS ==========\n")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "scientific_name",
    "sea_surface_temperature",
    "chlorophyll_a",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df.dropna(subset=required_columns).copy()

print("Valid environmental observations:", len(df))
print("Species found:", df["scientific_name"].nunique())


# ==========================================
# 3. SPECIES-WISE STATISTICS
# ==========================================

summary = (
    df.groupby("scientific_name")
    .agg(
        observation_count=("scientific_name", "size"),

        mean_sst=("sea_surface_temperature", "mean"),
        median_sst=("sea_surface_temperature", "median"),
        min_sst=("sea_surface_temperature", "min"),
        max_sst=("sea_surface_temperature", "max"),

        mean_chlorophyll=("chlorophyll_a", "mean"),
        median_chlorophyll=("chlorophyll_a", "median"),
        min_chlorophyll=("chlorophyll_a", "min"),
        max_chlorophyll=("chlorophyll_a", "max"),
    )
    .reset_index()
)

summary = summary.sort_values(
    by="observation_count",
    ascending=False
)

print("\n========== SPECIES ENVIRONMENTAL SUMMARY ==========\n")

print(summary.to_string(index=False))


# ==========================================
# 4. ENVIRONMENTAL RANGE ANALYSIS
# ==========================================

summary["sst_range"] = (
    summary["max_sst"] - summary["min_sst"]
)

summary["chlorophyll_range"] = (
    summary["max_chlorophyll"]
    - summary["min_chlorophyll"]
)

summary["sample_size_warning"] = summary[
    "observation_count"
].apply(
    lambda n: (
        "Low sample size"
        if n < 30
        else "Limited sample size"
        if n < 50
        else "Relatively larger sample"
    )
)


# ==========================================
# 5. SAVE SUMMARY
# ==========================================

summary_file = (
    OUTPUT_DIR
    / "species_environmental_summary.csv"
)

summary.to_csv(summary_file, index=False)

print("\nSummary saved:", summary_file)


# ==========================================
# 6. SST DISTRIBUTION
# ==========================================

plt.figure(figsize=(11, 6))

df.boxplot(
    column="sea_surface_temperature",
    by="scientific_name",
    rot=15
)

plt.title("Sea Surface Temperature by Fish Species")
plt.suptitle("")
plt.xlabel("Scientific Name")
plt.ylabel("Sea Surface Temperature (°C)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "species_sst_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. CHLOROPHYLL DISTRIBUTION
# ==========================================

plt.figure(figsize=(11, 6))

df.boxplot(
    column="chlorophyll_a",
    by="scientific_name",
    rot=15
)

plt.title("Chlorophyll-a Distribution by Fish Species")
plt.suptitle("")
plt.xlabel("Scientific Name")
plt.ylabel("Chlorophyll-a (mg/m³)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "species_chlorophyll_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. ENVIRONMENTAL RELATIONSHIP
# ==========================================

plt.figure(figsize=(10, 7))

for species, group in df.groupby("scientific_name"):

    plt.scatter(
        group["sea_surface_temperature"],
        group["chlorophyll_a"],
        label=species,
        alpha=0.7,
        s=45
    )

plt.title("Species-wise Environmental Distribution")
plt.xlabel("Sea Surface Temperature (°C)")
plt.ylabel("Chlorophyll-a (mg/m³)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "species_environmental_relationship.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. FINAL REPORT
# ==========================================

report_file = (
    OUTPUT_DIR
    / "species_environmental_analysis.txt"
)

with open(report_file, "w", encoding="utf-8") as file:

    file.write("BLUEFIN SPECIES ENVIRONMENTAL ANALYSIS\n")
    file.write("=" * 55 + "\n\n")

    file.write(
        f"Total observations: {len(df)}\n"
    )

    file.write(
        f"Total species: {df['scientific_name'].nunique()}\n\n"
    )

    file.write(
        summary.to_string(index=False)
    )

    file.write("\n\nSCIENTIFIC LIMITATIONS\n")
    file.write("-" * 40 + "\n")

    file.write(
        "1. The analysis uses presence-only fish observations.\n"
    )

    file.write(
        "2. Environmental measurements are available for only "
        "a small subset of all observations.\n"
    )

    file.write(
        "3. Species sample sizes are unequal.\n"
    )

    file.write(
        "4. Observed environmental ranges do not establish "
        "species habitat preferences.\n"
    )

    file.write(
        "5. Further spatial and temporal validation is needed "
        "before predictive modelling.\n"
    )


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n========== ANALYSIS COMPLETED ==========\n")

print("Generated files:")

for file in [
    summary_file,
    report_file,
    OUTPUT_DIR / "species_sst_distribution.png",
    OUTPUT_DIR / "species_chlorophyll_distribution.png",
    OUTPUT_DIR / "species_environmental_relationship.png",
]:

    print(file)

print("\nSpecies environmental analysis completed successfully.")