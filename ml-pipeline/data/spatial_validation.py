import sys
from pathlib import Path
import pandas as pd
from sqlalchemy import text
import geopandas as gpd
# Find the Bluefin root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add Bluefin root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

print("Project Root:", PROJECT_ROOT)

# Import database connection
from backend.app.db_connection import engine


def main():

    print("\n========== BLUEFIN SPATIAL PROCESSING ==========\n")

    # Retrieve observations
    with engine.connect() as conn:

        df = pd.read_sql(
            text("""
                SELECT
                    latitude,
                    longitude,
                    observation_date,
                    depth_m,
                    occurrence_status,
                    data_quality
                FROM fish_observations
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
            """),
            conn
        )

    print("Total observations retrieved:", len(df))

    # Validate coordinates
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

    print("Valid coordinates:", len(valid_df))
    print("Invalid coordinates:", len(df) - len(valid_df))

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(
        valid_df,
        geometry=gpd.points_from_xy(
            valid_df["longitude"],
            valid_df["latitude"]
        ),
        crs="EPSG:4326"
    )

    print("\nGeoDataFrame created successfully!")

    print("\nCoordinate Reference System:")
    print(gdf.crs)

    print("\nGeographical boundaries:")
    print(gdf.total_bounds)

    print("\nSample geographical records:")
    print(gdf.head())

    # Export geographical dataset
    output_path = (
        PROJECT_ROOT
        / "ml-pipeline"
        / "data"
        / "fish_observations.geojson"
    )

    gdf.to_file(output_path, driver="GeoJSON")

    print("\nGeoJSON exported successfully!")
    print("File:", output_path)

    print("\n========== PROCESSING COMPLETED ==========")


if __name__ == "__main__":
    main()