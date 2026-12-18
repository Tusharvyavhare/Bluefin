import geopandas as gpd
import folium
import os

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "species_h3_distribution.geojson"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "species_distribution_map.html"
)

# ==========================================
# 2. LOAD SPECIES H3 DATA
# ==========================================

print("\n========== BLUEFIN SPECIES MAP ==========\n")

print("Loading species distribution data...")

gdf = gpd.read_file(INPUT_FILE)

if gdf.empty:
    raise ValueError("Species GeoJSON file is empty!")

print("Total records:", len(gdf))

print("Species found:")
print(gdf["scientific_name"].unique())

# ==========================================
# 3. CREATE WORLD MAP
# ==========================================

world_map = folium.Map(
    location=[15, 0],
    zoom_start=2,
    min_zoom=2,
    max_zoom=12,
    tiles=None
)

# Esri base map
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles © Esri, HERE, Garmin, OpenStreetMap contributors",
    name="Esri World Street Map",
    overlay=False,
    control=True,
    show=True
).add_to(world_map)

# ==========================================
# 4. SPECIES-WISE LAYERS
# ==========================================

species_list = gdf["scientific_name"].dropna().unique()

for index, species in enumerate(species_list):

    species_data = gdf[
        gdf["scientific_name"] == species
    ].copy()

    common_name = species_data["common_name"].iloc[0]

    max_count = int(
        species_data["observation_count"].max()
    )

    min_count = int(
        species_data["observation_count"].min()
    )

    print(f"\nProcessing: {common_name}")
    print("Scientific name:", species)
    print("H3 cells:", len(species_data))
    print("Maximum observations in one cell:", max_count)

    # Independent color scale for each species
    color_scale = max(max_count, min_count + 1)

    def style_function(feature, scale=color_scale):
        count = feature["properties"]["observation_count"]

        ratio = min(count / scale, 1)

        red = int(255 * ratio)
        green = int(180 * (1 - ratio))
        blue = 60

        return {
            "fillColor": f"#{red:02x}{green:02x}{blue:02x}",
            "color": "#222222",
            "weight": 0.6,
            "fillOpacity": 0.65
        }

    # Create species layer
    species_layer = folium.FeatureGroup(
        name=f"{common_name} ({species})",
        show=(index == 0)
    )

    folium.GeoJson(
        species_data,
        name=common_name,
        style_function=style_function,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "h3_cell",
                "scientific_name",
                "common_name",
                "observation_count"
            ],
            aliases=[
                "H3 Cell:",
                "Scientific Name:",
                "Common Name:",
                "Observations:"
            ],
            sticky=True
        )
    ).add_to(species_layer)

    species_layer.add_to(world_map)

# ==========================================
# 5. LAYER CONTROL
# ==========================================

folium.LayerControl(
    collapsed=False
).add_to(world_map)

# ==========================================
# 6. SAVE MAP
# ==========================================

world_map.save(OUTPUT_FILE)

print("\n==========================================")
print("SPECIES MAP GENERATED SUCCESSFULLY!")
print("==========================================")

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nOpen the HTML file in your browser.")