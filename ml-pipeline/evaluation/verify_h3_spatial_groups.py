
from pathlib import Path
import pandas as pd
import h3

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "model_evaluation"
    / "bluefin_spatial_groups.csv"
)

df = pd.read_csv(INPUT_FILE)

print("\n" + "=" * 65)
print("BLUEFIN H3 COORDINATE VALIDATION")
print("=" * 65)

for resolution in [3, 4, 5]:

    column = f"h3_res_{resolution}"

    print(f"\nH3 RESOLUTION {resolution}")
    print("-" * 65)

    # Recalculate H3 cells from original coordinates
    calculated = df.apply(
        lambda row: h3.latlng_to_cell(
            row["latitude"],
            row["longitude"],
            resolution
        ),
        axis=1
    )

    # Compare saved and recalculated cells
    mismatches = (df[column] != calculated).sum()

    print("Total observations:", len(df))
    print("Saved unique cells:", df[column].nunique())
    print("Recalculated unique cells:", calculated.nunique())
    print("Coordinate mismatches:", mismatches)

    counts = calculated.value_counts()

    print("Maximum observations per cell:", counts.max())
    print("Average observations per cell:", round(counts.mean(), 2))

    if mismatches == 0:
        print("STATUS: PASSED")
    else:
        print("STATUS: FAILED")

print("\n" + "=" * 65)
print("COORDINATE VALIDATION COMPLETED")
print("=" * 65)
