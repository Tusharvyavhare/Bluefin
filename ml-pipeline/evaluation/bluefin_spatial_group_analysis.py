from pathlib import Path

import pandas as pd
import h3


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_ml_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# LOAD DATA
# =====================================================

print("\n" + "=" * 65)
print("BLUEFIN SPATIAL GROUP ANALYSIS")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

print("\nTotal observations:", len(df))


# =====================================================
# GENERATE H3 CELLS
# =====================================================

for resolution in [3, 4, 5]:

    print(f"\n\nH3 RESOLUTION {resolution}")
    print("-" * 65)

    df[f"h3_res_{resolution}"] = df.apply(
        lambda row: h3.latlng_to_cell(
            row["latitude"],
            row["longitude"],
            resolution
        ),
        axis=1
    )

    groups = df[f"h3_res_{resolution}"]

    print("Unique H3 cells:", groups.nunique())

    print("Observations:", len(groups))

    print(
        "Average observations per cell:",
        round(groups.value_counts().mean(), 2)
    )

    print(
        "Largest cell:",
        groups.value_counts().max()
    )

    print(
        "Cells containing multiple species:",
        df.groupby(f"h3_res_{resolution}")[
            "scientific_name"
        ].nunique().gt(1).sum()
    )


# =====================================================
# SPECIES DISTRIBUTION BY H3 RESOLUTION 4
# =====================================================

print("\n\nSPECIES GEOGRAPHIC COVERAGE")
print("-" * 65)

species_spatial = (
    df.groupby("scientific_name")
    .agg(
        observations=("observation_id", "count"),
        unique_h3_cells=("h3_res_4", "nunique"),
        unique_species_locations=("h3_res_5", "nunique")
    )
    .reset_index()
)

print(species_spatial.to_string(index=False))


# =====================================================
# SAVE RESULTS
# =====================================================

df.to_csv(
    OUTPUT_DIR / "bluefin_spatial_groups.csv",
    index=False
)

species_spatial.to_csv(
    OUTPUT_DIR / "species_spatial_coverage.csv",
    index=False
)

print("\n\nAnalysis completed.")

print("Output directory:", OUTPUT_DIR)