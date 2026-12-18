import sys
from pathlib import Path

import pandas as pd
import geopandas as gpd
import h3

from sqlalchemy import text
from shapely.geometry import Polygon

# ==========================================
# BLUEFIN CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

OUTPUT_GEOJSON = DATA_DIR / "species_h3_distribution.geojson"

OUTPUT_CSV = DATA_DIR / "species_h3_distribution.csv"

H3_RESOLUTION = 5


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n========== BLUEFIN SPECIES SPATIAL ANALYSIS ==========\n")

    # 1. Retrieve observations and species information

    print("Loading species observations from PostgreSQL...")

    query = text("""
        SELECT
            fs.scientific_name,
            fs.common_name,
            fo.latitude,
            fo.longitude
        FROM fish_observations fo
        JOIN fish_species fs
            ON fo.species_id = fs.id
        WHERE
            fo.latitude IS NOT NULL
            AND fo.longitude IS NOT NULL
            AND fo.latitude BETWEEN -90 AND 90
            AND fo.longitude BETWEEN -180 AND 180
    """)

    df = pd.read_sql_query(query, engine)

    if df.empty:
        raise ValueError("No species observations found!")

    print("Total observations:", len(df))

    print(
        "Unique species:",
        df["scientific_name"].nunique()
    )

    # 2. Assign H3 cells

    print("\nAssigning H3 cells to species observations...")

    df["h3_cell"] = df.apply(
        lambda row: h3.latlng_to_cell(
            row["latitude"],
            row["longitude"],
            H3_RESOLUTION
        ),
        axis=1
    )

    # 3. Group by species and H3 cell

    print("Grouping observations by species and location...")

    species_counts = (
        df.groupby(
            [
                "scientific_name",
                "common_name",
                "h3_cell"
            ],
            dropna=False
        )
        .size()
        .reset_index(name="observation_count")
    )

    print("Species-cell combinations:", len(species_counts))

    # 4. Generate H3 polygons

    print("\nGenerating species-specific hexagons...")

    polygons = []

    for cell in species_counts["h3_cell"]:

        boundary = h3.cell_to_boundary(cell)

        polygon = Polygon([
            (longitude, latitude)
            for latitude, longitude in boundary
        ])

        polygons.append(polygon)

    # 5. Create GeoDataFrame

    species_gdf = gpd.GeoDataFrame(
        species_counts,
        geometry=polygons,
        crs="EPSG:4326"
    )

    # 6. Validate geometries

    print("\nValidating geometries...")

    print("All geometries valid:", species_gdf.geometry.is_valid.all())

    # 7. Export GeoJSON

    species_gdf.to_file(
        OUTPUT_GEOJSON,
        driver="GeoJSON"
    )

    print("\nGeoJSON exported:", OUTPUT_GEOJSON)

    # 8. Export CSV

    species_counts.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("CSV exported:", OUTPUT_CSV)

    # 9. Species summary

    print("\n========== SPECIES SUMMARY ==========")

    summary = (
        df.groupby("scientific_name")
        .size()
        .reset_index(name="total_observations")
        .sort_values(
            by="total_observations",
            ascending=False
        )
    )

    print(summary.to_string(index=False))

    print("\n========== PROCESSING SUMMARY ==========")

    print("Total observations:", len(df))

    print("Unique species:", df["scientific_name"].nunique())

    print("Species-cell combinations:", len(species_counts))

    print("H3 resolution:", H3_RESOLUTION)

    print("\n========== PROCESSING COMPLETED ==========")


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    main()