
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "bluefin_environmental_clusters.csv"
)

STAT_FILE = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "visualizations"
    / "cluster_statistical_validation.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "visualizations"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_COLUMN = "environmental_cluster"

print("\n========== BLUEFIN CLUSTER VALIDATION VISUALIZATION ==========\n")


# ==========================================
# 2. LOAD DATA
# ==========================================

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

if not STAT_FILE.exists():
    raise FileNotFoundError(STAT_FILE)

df = pd.read_csv(DATA_FILE)
stats = pd.read_csv(STAT_FILE)

required_columns = [
    CLUSTER_COLUMN,
    "sea_surface_temperature",
    "chlorophyll_a"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required_columns).copy()

clusters = sorted(df[CLUSTER_COLUMN].unique())

if len(clusters) != 2:
    raise ValueError("Expected exactly two environmental clusters.")

print("Observations:", len(df))
print("Clusters:", clusters)


# ==========================================
# 3. EXTRACT STATISTICAL RESULTS
# ==========================================

def get_stat(feature):

    row = stats.loc[
        stats["feature"] == feature
    ]

    if row.empty:
        raise ValueError(
            f"Statistical result missing for {feature}"
        )

    return row.iloc[0]


sst_stats = get_stat("sea_surface_temperature")
chl_stats = get_stat("chlorophyll_a")


def significance_label(p_value):

    if p_value < 0.001:
        return "***"

    elif p_value < 0.01:
        return "**"

    elif p_value < 0.05:
        return "*"

    return "ns"


# ==========================================
# 4. SST BOXPLOT
# ==========================================

print("\nGenerating SST comparison...")

sst_data = [
    df.loc[
        df[CLUSTER_COLUMN] == cluster,
        "sea_surface_temperature"
    ].values
    for cluster in clusters
]

fig, ax = plt.subplots(figsize=(9, 6))

ax.boxplot(
    sst_data,
    tick_labels=[f"Cluster {c}" for c in clusters],
    patch_artist=True,
    showmeans=True
)

ax.set_title(
    "Sea Surface Temperature by Environmental Cluster",
    fontsize=14
)

ax.set_xlabel("Environmental Cluster")
ax.set_ylabel("Sea Surface Temperature (°C)")

ax.grid(axis="y", alpha=0.3)

y_max = df["sea_surface_temperature"].max()
y_min = df["sea_surface_temperature"].min()

ax.text(
    0.5,
    0.95,
    (
        f"Adjusted p-value: "
        f"{sst_stats['adjusted_p_value']:.3e}\n"
        f"Effect size: "
        f"{sst_stats['rank_biserial_correlation']:.4f}"
    ),
    transform=ax.transAxes,
    ha="center",
    va="top"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_sst_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 5. CHLOROPHYLL BOXPLOT
# ==========================================

print("Generating chlorophyll comparison...")

chl_data = [
    df.loc[
        df[CLUSTER_COLUMN] == cluster,
        "chlorophyll_a"
    ].values
    for cluster in clusters
]

fig, ax = plt.subplots(figsize=(9, 6))

ax.boxplot(
    chl_data,
    tick_labels=[f"Cluster {c}" for c in clusters],
    patch_artist=True,
    showmeans=True
)

ax.set_title(
    "Chlorophyll-a by Environmental Cluster",
    fontsize=14
)

ax.set_xlabel("Environmental Cluster")
ax.set_ylabel("Chlorophyll-a (mg/m³)")

ax.grid(axis="y", alpha=0.3)

ax.text(
    0.5,
    0.95,
    (
        f"Adjusted p-value: "
        f"{chl_stats['adjusted_p_value']:.3e}\n"
        f"Effect size: "
        f"{chl_stats['rank_biserial_correlation']:.4f}"
    ),
    transform=ax.transAxes,
    ha="center",
    va="top"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_chlorophyll_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. COMBINED ENVIRONMENTAL COMPARISON
# ==========================================

print("Generating combined comparison...")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)

# SST
axes[0].boxplot(
    sst_data,
    tick_labels=[f"Cluster {c}" for c in clusters],
    showmeans=True
)

axes[0].set_title("Sea Surface Temperature")
axes[0].set_ylabel("Temperature (°C)")
axes[0].grid(axis="y", alpha=0.3)

# Chlorophyll
axes[1].boxplot(
    chl_data,
    tick_labels=[f"Cluster {c}" for c in clusters],
    showmeans=True
)

axes[1].set_title("Chlorophyll-a")
axes[1].set_ylabel("Concentration (mg/m³)")
axes[1].grid(axis="y", alpha=0.3)

fig.suptitle(
    "Bluefin Environmental Cluster Comparison",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_combined_environmental_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. EFFECT SIZE COMPARISON
# ==========================================

print("Generating effect size comparison...")

effect_sizes = [
    sst_stats["rank_biserial_correlation"],
    chl_stats["rank_biserial_correlation"]
]

feature_names = [
    "Sea Surface Temperature",
    "Chlorophyll-a"
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    feature_names,
    effect_sizes
)

ax.set_title(
    "Environmental Cluster Effect Size Comparison",
    fontsize=14
)

ax.set_ylabel("Rank-Biserial Correlation")
ax.set_ylim(-1.05, 1.05)

ax.axhline(0, linewidth=0.8)
ax.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, effect_sizes):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.04,
        f"{value:.4f}",
        ha="center"
    )

plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_effect_size_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n========== VISUALIZATION COMPLETED ==========\n")

generated_files = [
    "validation_sst_comparison.png",
    "validation_chlorophyll_comparison.png",
    "validation_combined_environmental_comparison.png",
    "validation_effect_size_comparison.png"
]

for filename in generated_files:

    file_path = OUTPUT_DIR / filename

    if file_path.exists():
        print("[SUCCESS]", filename)
    else:
        print("[FAILED]", filename)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\n=============================================")
