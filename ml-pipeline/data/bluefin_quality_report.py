import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

SPATIAL = DATA_DIR / "land_ocean_validation.csv"
HABITAT = DATA_DIR / "habitat_validation_report.csv"
TEMPORAL = DATA_DIR / "temporal_depth_validation.csv"

OUTPUT = DATA_DIR / "bluefin_final_quality_report.csv"
SUMMARY = DATA_DIR / "bluefin_final_quality_summary.txt"


def main():

    print("\n========== BLUEFIN FINAL QUALITY REPORT ==========")

    spatial = pd.read_csv(SPATIAL)
    habitat = pd.read_csv(HABITAT)
    temporal = pd.read_csv(TEMPORAL)

    # Merge observation-level reports
    result = spatial.merge(
        temporal[
            [
                "observation_id",
                "date_status",
                "depth_status"
            ]
        ],
        on="observation_id",
        how="left",
        validate="one_to_one"
    )

    # Add species-level habitat information
    result = result.merge(
        habitat[
            [
                "scientific_name",
                "habitat_validation"
            ]
        ],
        on="scientific_name",
        how="left",
        validate="many_to_one"
    )

    # ==================================
    # QUALITY FLAGS
    # ==================================

    result["quality_flags"] = ""

    result.loc[
        result["location_class"] == "LAND_INTERSECTION",
        "quality_flags"
    ] += "LAND_INTERSECTION;"

    result.loc[
        result["date_status"] == "MISSING_OR_INVALID_DATE",
        "quality_flags"
    ] += "DATE_ISSUE;"

    result.loc[
        result["depth_status"] == "MISSING_DEPTH",
        "quality_flags"
    ] += "MISSING_DEPTH;"

    result.loc[
        result["depth_status"] == "DEEP_WATER_REVIEW",
        "quality_flags"
    ] += "DEEP_WATER_REVIEW;"

    result.loc[
        result["habitat_validation"] == "MARINE_SPECIES_LAND_REVIEW",
        "quality_flags"
    ] += "MARINE_HABITAT_REVIEW;"

    result.loc[
        result["habitat_validation"] == "HABITAT_NOT_CLASSIFIED",
        "quality_flags"
    ] += "HABITAT_NOT_CLASSIFIED;"

    # ==================================
    # PROVISIONAL QUALITY SCORE
    # ==================================

    result["quality_score"] = 100

    result.loc[
        result["location_class"] == "LAND_INTERSECTION",
        "quality_score"
    ] -= 25

    result.loc[
        result["date_status"] == "MISSING_OR_INVALID_DATE",
        "quality_score"
    ] -= 10

    result.loc[
        result["depth_status"] == "MISSING_DEPTH",
        "quality_score"
    ] -= 5

    result.loc[
        result["depth_status"] == "DEEP_WATER_REVIEW",
        "quality_score"
    ] -= 5

    result.loc[
        result["habitat_validation"] == "MARINE_SPECIES_LAND_REVIEW",
        "quality_score"
    ] -= 10

    result["quality_score"] = result["quality_score"].clip(0, 100)

    result["quality_category"] = pd.cut(
        result["quality_score"],
        bins=[-1, 49, 74, 89, 100],
        labels=["LOW", "MODERATE", "GOOD", "HIGH"]
    )

    # ==================================
    # REPORT
    # ==================================

    result.to_csv(OUTPUT, index=False)

    print("\nTotal observations:", len(result))

    print("\nQuality categories:")
    print(result["quality_category"].value_counts().to_string())

    print("\nQuality flags:")
    print(
        result["quality_flags"]
        .replace("", "NO_FLAGS")
        .value_counts()
        .head(15)
        .to_string()
    )

    print("\nAverage quality score:",
          round(result["quality_score"].mean(), 2))

    print("\nOutput:", OUTPUT)

    summary = [
        "BLUEFIN FINAL DATA QUALITY REPORT",
        "==================================",
        f"Total observations: {len(result)}",
        f"Average provisional quality score: {result['quality_score'].mean():.2f}",
        "",
        "QUALITY CATEGORIES:",
        result["quality_category"].value_counts().to_string(),
        "",
        "QUALITY FLAGS:",
        result["quality_flags"].replace("", "NO_FLAGS").value_counts().to_string(),
        "",
        "Scores are provisional screening indicators.",
        "They are not scientifically validated probabilities.",
        "No database records were modified or deleted."
    ]

    SUMMARY.write_text("\n".join(summary), encoding="utf-8")

    print("\nSummary:", SUMMARY)
    print("\n========== COMPLETED ==========")


if __name__ == "__main__":
    main()