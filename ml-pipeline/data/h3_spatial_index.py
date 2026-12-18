import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import h3

from shapely.geometry import Polygon

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

INPUT_FILE = DATA_DIR / "fish_observations.geojson"

OUTPUT_GEOJSON = DATA_DIR / "h3_fish_distribution.geojson"

OUTPUT_CSV = DATA_DIR / "h3_fish_distribution.csv"

# H3 resolution
H3_RESOLUTION = 5


# --------------------------------------------------
# MAIN PROCESSING
# --------------------------------------------------

def main():

    print("\n========== BLUEFIN H3 SPATIAL INDEXING ==========\n")

    # 1. Load GeoJSON
    print("Loading fish observations...")

    gdf = gpd.read_file(INPUT_FILE)

    print("Total observations:", len(gdf))

    # 2. Verify coordinates
    gdf = gdf[
        gdf.geometry.notnull()
        & gdf.geometry.is_valid
    ].copy()

    gdf = gdf[
        gdf.geometry.geom_type == "Point"
    ].copy()

    print("Valid point geometries:", len(gdf))

    # 3. Assign H3 cell IDs
    print("\nAssigning H3 hexagonal cells...")

    gdf["h3_cell"] = gdf.geometry.apply(
        lambda point: h3.latlng_to_cell(
            point.y,
            point.x,
            H3_RESOLUTION
        )
    )

    # 4. Count observations per cell
    print("Calculating observations per cell...")

    cell_counts = (
        gdf.groupby("h3_cell")
        .size()
        .reset_index(name="observation_count")
    )

    print("Unique H3 cells:", len(cell_counts))

    # 5. Generate hexagonal polygons
    print("\nGenerating hexagonal geometries...")

    polygons = []

    for cell in cell_counts["h3_cell"]:

        boundary = h3.cell_to_boundary(cell)

        polygon = Polygon([
            (longitude, latitude)
            for latitude, longitude in boundary
        ])

        polygons.append(polygon)

    # 6. Create spatial GeoDataFrame
    h3_gdf = gpd.GeoDataFrame(
        cell_counts,
        geometry=polygons,
        crs="EPSG:4326"
    )

    # 7. Validate geometries
    print("\nValidating H3 geometries...")

    print("Total cells:", len(h3_gdf))

    print(
        "All geometries valid:",
        h3_gdf.geometry.is_valid.all()
    )

    # 8. Export GeoJSON
    h3_gdf.to_file(
        OUTPUT_GEOJSON,
        driver="GeoJSON"
    )

    print("\nGeoJSON exported:", OUTPUT_GEOJSON)

    # 9. Export CSV
    cell_counts.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("CSV exported:", OUTPUT_CSV)

    # 10. Display summary
    print("\n========== H3 SUMMARY ==========")

    print("H3 version:", h3.__version__)

    print("H3 resolution:", H3_RESOLUTION)

    print("Total observations:", len(gdf))

    print("Unique hexagonal cells:", len(h3_gdf))

    print("\nTop 10 cells by observation count:")

    print(
        cell_counts.sort_values(
            by="observation_count",
            ascending=False
        ).head(10).to_string(index=False)
    )

    print("\n========== PROCESSING COMPLETED ==========")


if __name__ == "__main__":
    main()