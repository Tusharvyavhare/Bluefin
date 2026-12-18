import geopandas as gpd
import folium
import branca.colormap as cm

from pathlib import Path


# ==========================================
# BLUEFIN CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "ml-pipeline" / "data"

INPUT_FILE = DATA_DIR / "h3_fish_distribution.geojson"

OUTPUT_FILE = DATA_DIR / "bluefin_global_map.html"


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n========== BLUEFIN GLOBAL FISH MAP ==========\n")

    # 1. Load H3 geographic data
    print("Loading H3 distribution data...")

    gdf = gpd.read_file(INPUT_FILE)

    print("Total hexagonal cells:", len(gdf))

    # 2. Verify data
    if gdf.empty:
        raise ValueError("H3 dataset is empty!")

    if not gdf.geometry.is_valid.all():
        raise ValueError("Invalid H3 geometries detected!")

    if "observation_count" not in gdf.columns:
        raise ValueError("Observation count column is missing!")

    # 3. Find observation count range
    minimum = int(gdf["observation_count"].min())

    maximum = int(gdf["observation_count"].max())

    print("Minimum observations:", minimum)

    print("Maximum observations:", maximum)

    # ==========================================
    # 4. CREATE GLOBAL MAP
    # ==========================================

    print("\nCreating global map...")

    world_map = folium.Map(
        location=[15, 0],
        zoom_start=2,
        min_zoom=2,
        max_zoom=12,
        tiles=None
    )

    # Add Esri World Street Map
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Street_Map/MapServer/tile/{z}/{y}/{x}"
        ),
        attr=(
            "Tiles © Esri, HERE, Garmin, "
            "OpenStreetMap contributors"
        ),
        name="Esri World Street Map",
        overlay=False,
        control=True,
        show=True
    ).add_to(world_map)

    # ==========================================
    # 5. CREATE COLOR SCALE
    # ==========================================

    color_scale = cm.LinearColormap(
        colors=[
            "#fff7bc",
            "#fec44f",
            "#fe9929",
            "#ec7014",
            "#cc4c02"
        ],
        vmin=minimum,
        vmax=max(maximum, minimum + 1),
        caption="Fish Observation Count per H3 Cell"
    )

    # ==========================================
    # 6. DEFINE HEXAGON STYLING
    # ==========================================

    def style_function(feature):

        count = feature["properties"]["observation_count"]

        return {
            "fillColor": color_scale(count),
            "color": "#333333",
            "weight": 0.7,
            "fillOpacity": 0.7
        }

    # ==========================================
    # 7. ADD H3 HEXAGONAL LAYER
    # ==========================================

    print("Adding hexagonal cells...")

    folium.GeoJson(
        gdf.to_json(),
        name="Fish Observation Density",
        style_function=style_function,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "h3_cell",
                "observation_count"
            ],
            aliases=[
                "H3 Cell:",
                "Observations:"
            ],
            localize=True
        )
    ).add_to(world_map)

    # ==========================================
    # 8. ADD LEGEND
    # ==========================================

    color_scale.add_to(world_map)

    # ==========================================
    # 9. ADD LAYER CONTROL
    # ==========================================

    folium.LayerControl(
        collapsed=False
    ).add_to(world_map)

    # ==========================================
    # 10. SAVE MAP
    # ==========================================

    world_map.save(str(OUTPUT_FILE))

    print("\nMap generated successfully!")

    print("Output:", OUTPUT_FILE)

    # ==========================================
    # 11. DISPLAY SUMMARY
    # ==========================================

    print("\n========== MAP SUMMARY ==========")

    print(
        "Total observations:",
        int(gdf["observation_count"].sum())
    )

    print("Total H3 cells:", len(gdf))

    print("Minimum cell count:", minimum)

    print("Maximum cell count:", maximum)

    print("\nBasemap: Esri World Street Map")

    print("H3 visualization: Enabled")

    print("\n========== PROCESSING COMPLETED ==========")


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    main()