import sys
from pathlib import Path

import pandas as pd
import geopandas as gpd

from sqlalchemy import text

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

LAND_FILE = (
    DATA_DIR
    / "boundaries"
    / "natural_earth"
    / "ne_10m_land.shp"
)

OUTPUT_CSV = DATA_DIR / "land_ocean_validation.csv"

OUTPUT_SUMMARY = DATA_DIR / "land_ocean_summary.txt"


# ==========================================
# 2. LOAD OBSERVATIONS
# ==========================================

def load_observations():

    print("\nLoading observations from PostgreSQL...")

    query = text("""
        SELECT
            fo.id::text AS observation_id,
            fs.scientific_name,
            fs.common_name,
            ds.source_name,
            fo.external_record_id,
            fo.latitude,
            fo.longitude,
            fo.observation_date,
            fo.depth_m
        FROM fish_observations fo

        JOIN fish_species fs
            ON fo.species_id = fs.id

        JOIN data_sources ds
            ON fo.source_id = ds.id
    """)

    with engine.connect() as conn:
        df = pd.read_sql_query(query, conn)

    print("Total observations retrieved:", len(df))

    return df


# ==========================================
# 3. LOAD LAND POLYGONS
# ==========================================

def load_land():

    print("\nLoading Natural Earth land polygons...")

    if not LAND_FILE.exists():
        raise FileNotFoundError(LAND_FILE)

    land = gpd.read_file(LAND_FILE)

    if land.empty:
        raise ValueError("Land dataset is empty.")

    if land.crs is None:
        raise ValueError("Land dataset CRS is missing.")

    land = land.to_crs("EPSG:4326")

    # Remove missing geometries
    land = land[
        land.geometry.notna()
        & ~land.geometry.is_empty
    ].copy()

    # Repair invalid geometries
    invalid_before = (~land.geometry.is_valid).sum()

    if invalid_before:
        land.geometry = land.geometry.make_valid()

    invalid_after = (~land.geometry.is_valid).sum()

    print("Land features:", len(land))
    print("Invalid before repair:", invalid_before)
    print("Invalid after repair:", invalid_after)

    print("Land polygons loaded successfully.")

    return land[["geometry"]]


# ==========================================
# 4. COORDINATE VALIDATION
# ==========================================

def validate_locations(df, land):

    print("\n========== COORDINATE VALIDATION ==========")

    df = df.copy()

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    valid = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    valid_df = df.loc[valid].copy()

    invalid_df = df.loc[~valid].copy()

    print("Valid coordinates:", len(valid_df))
    print("Invalid or missing coordinates:", len(invalid_df))

    # Default classification
    df["location_class"] = "INVALID_COORDINATES"

    # ======================================
    # 5. SPATIAL JOIN
    # ======================================

    print("\nChecking coordinates against land polygons...")

    points = gpd.GeoDataFrame(
        valid_df,
        geometry=gpd.points_from_xy(
            valid_df["longitude"],
            valid_df["latitude"]
        ),
        crs="EPSG:4326"
    )

    # Spatial join instead of global union_all()
    joined = gpd.sjoin(
        points,
        land,
        how="left",
        predicate="intersects"
    )

    land_indices = set(
        joined.loc[
            joined["index_right"].notna()
        ].index
    )

    ocean_indices = set(valid_df.index) - land_indices

    df.loc[list(land_indices), "location_class"] = (
        "LAND_INTERSECTION"
    )

    df.loc[list(ocean_indices), "location_class"] = (
        "OCEAN_CANDIDATE"
    )

    print("Land intersections:", len(land_indices))
    print("Ocean candidates:", len(ocean_indices))

    return df


# ==========================================
# 6. GENERATE REPORT
# ==========================================

def generate_report(result):

    print("\n========== VALIDATION REPORT ==========")

    total = len(result)

    summary_counts = result["location_class"].value_counts()

    land_count = summary_counts.get("LAND_INTERSECTION", 0)

    ocean_count = summary_counts.get("OCEAN_CANDIDATE", 0)

    invalid_count = summary_counts.get("INVALID_COORDINATES", 0)

    print("Total observations:", total)
    print("Land intersections:", land_count)
    print("Ocean candidates:", ocean_count)
    print("Invalid coordinates:", invalid_count)

    print(
        "Classification total:",
        land_count + ocean_count + invalid_count
    )

    print("\nSource-wise distribution:")

    print(
        result.groupby(
            ["source_name", "location_class"]
        ).size().to_string()
    )

    print("\nTop species with land intersections:")

    land_species = (
        result[
            result["location_class"] == "LAND_INTERSECTION"
        ]
        .groupby("scientific_name")
        .size()
        .sort_values(ascending=False)
        .head(20)
    )

    print(land_species.to_string())

    # Export CSV
    result.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # Generate summary
    summary = [
        "BLUEFIN LAND/OCEAN VALIDATION REPORT",
        "====================================",
        f"Total observations: {total}",
        f"Land intersections: {land_count}",
        f"Ocean candidates: {ocean_count}",
        f"Invalid coordinates: {invalid_count}",
        "",
        "IMPORTANT:",
        "LAND_INTERSECTION means the point intersects a land polygon.",
        "OCEAN_CANDIDATE is not confirmed marine habitat.",
        "INVALID_COORDINATES includes missing or out-of-range coordinates.",
        "No database records were modified or deleted."
    ]

    OUTPUT_SUMMARY.write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("\nCSV:", OUTPUT_CSV)
    print("Summary:", OUTPUT_SUMMARY)


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("\n==========================================")
    print("BLUEFIN SPATIAL VALIDATION ENGINE")
    print("==========================================")

    df = load_observations()

    land = load_land()

    result = validate_locations(df, land)

    generate_report(result)

    print("\nSPATIAL VALIDATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()