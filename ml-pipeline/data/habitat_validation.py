import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

SPATIAL_FILE = DATA_DIR / "land_ocean_validation.csv"

OUTPUT_FILE = DATA_DIR / "habitat_validation_report.csv"


def main():

    print("\n========== BLUEFIN HABITAT VALIDATION ==========")

    if not SPATIAL_FILE.exists():
        raise FileNotFoundError(SPATIAL_FILE)

    spatial = pd.read_csv(SPATIAL_FILE)

    query = text("""
        SELECT
            fs.scientific_name,
            fs.common_name,
            fs.habitat,
            fs.is_marine,
            fs.is_brackish,
            fs.is_freshwater,
            COUNT(fo.id) AS total_observations

        FROM fish_species fs

        LEFT JOIN fish_observations fo
            ON fo.species_id = fs.id

        GROUP BY
            fs.id,
            fs.scientific_name,
            fs.common_name,
            fs.habitat,
            fs.is_marine,
            fs.is_brackish,
            fs.is_freshwater

        ORDER BY fs.scientific_name
    """)

    with engine.connect() as conn:
        species = pd.read_sql_query(query, conn)

    # Aggregate spatial classifications by species
    counts = (
        spatial.groupby(
            ["scientific_name", "location_class"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    result = species.merge(
        counts,
        on="scientific_name",
        how="left"
    )

    for column in [
        "LAND_INTERSECTION",
        "OCEAN_CANDIDATE",
        "INVALID_COORDINATES"
    ]:
        if column not in result.columns:
            result[column] = 0

        result[column] = result[column].fillna(0).astype(int)

    # Habitat validation
    def classify(row):

        marine = row["is_marine"] is True
        freshwater = row["is_freshwater"] is True
        brackish = row["is_brackish"] is True

        if pd.isna(row["is_marine"]):
            marine = False

        if pd.isna(row["is_freshwater"]):
            freshwater = False

        if pd.isna(row["is_brackish"]):
            brackish = False

        habitats = sum([marine, freshwater, brackish])

        if habitats == 0:
            return "HABITAT_NOT_CLASSIFIED"

        if habitats > 1:
            return "MIXED_HABITAT"

        if marine and row["LAND_INTERSECTION"] > 0:
            return "MARINE_SPECIES_LAND_REVIEW"

        if freshwater and row["OCEAN_CANDIDATE"] > 0:
            return "FRESHWATER_SPECIES_OCEAN_REVIEW"

        return "HABITAT_CONSISTENT_SCREENING"

    result["habitat_validation"] = result.apply(
        classify,
        axis=1
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRegistered species:", len(result))

    print("\nHabitat validation summary:")

    print(
        result["habitat_validation"]
        .value_counts()
        .to_string()
    )

    print("\nOutput:", OUTPUT_FILE)

    print("\n========== COMPLETED ==========")


if __name__ == "__main__":
    main()