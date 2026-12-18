import sys
import time
import csv
from pathlib import Path

import requests
from sqlalchemy import text

# Locate Bluefin project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

WORMS_API = "https://www.marinespecies.org/rest"

REPORT_PATH = (
    PROJECT_ROOT
    / "ml-pipeline"
    / "data"
    / "habitat_flags_report.csv"
)


def convert_flag(value):
    """Convert WoRMS 0/1/NULL into Python True/False/None."""

    if value is None:
        return None

    if value is True or value == 1 or str(value).strip() == "1":
        return True

    if value is False or value == 0 or str(value).strip() == "0":
        return False

    raise ValueError(f"Unexpected habitat flag: {value}")


def main():

    # Fetch all registered species
    with engine.connect() as conn:
        species_list = conn.execute(
            text("""
                SELECT id, scientific_name, aphia_id
                FROM fish_species
                ORDER BY scientific_name
            """)
        ).mappings().all()

    print("Total species:", len(species_list))

    verified_records = []
    failed_records = []

    session = requests.Session()

    for species in species_list:

        name = species["scientific_name"]
        aphia_id = species["aphia_id"]

        print("\nChecking:", name)

        try:
            url = f"{WORMS_API}/AphiaRecordByAphiaID/{aphia_id}"

            response = session.get(url, timeout=30)
            response.raise_for_status()

            record = response.json()

            if not isinstance(record, dict):
                raise ValueError("Invalid WoRMS response")

            if record.get("AphiaID") != aphia_id:
                raise ValueError("Aphia ID mismatch")

            if record.get("scientificname", "").casefold() != name.casefold():
                raise ValueError("Scientific name mismatch")

            if record.get("rank", "").lower() != "species":
                raise ValueError("Taxonomic rank is not Species")

            if record.get("status", "").lower() != "accepted":
                raise ValueError(
                    f"Taxonomic status: {record.get('status')}"
                )

            if record.get("valid_AphiaID") != aphia_id:
                raise ValueError("Accepted Aphia ID mismatch")

            flags = {
                "is_marine": convert_flag(record.get("isMarine")),
                "is_brackish": convert_flag(record.get("isBrackish")),
                "is_freshwater": convert_flag(record.get("isFreshwater"))
            }

            verified_records.append({
                "id": species["id"],
                "scientific_name": name,
                "aphia_id": aphia_id,
                **flags,
                "status": "Verified"
            })

            print("Verified:", flags)

        except Exception as error:

            failed_records.append({
                "scientific_name": name,
                "aphia_id": aphia_id,
                "status": f"Failed: {error}"
            })

            print("Failed:", error)

        time.sleep(0.3)

    # Update only successfully verified records
    updated = 0

    with engine.begin() as conn:

        for record in verified_records:

            result = conn.execute(
                text("""
                    UPDATE fish_species
                    SET
                        is_marine = :is_marine,
                        is_brackish = :is_brackish,
                        is_freshwater = :is_freshwater
                    WHERE id = :id
                """),
                record
            )

            updated += result.rowcount

    # Save verification report
    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scientific_name",
                "aphia_id",
                "is_marine",
                "is_brackish",
                "is_freshwater",
                "status"
            ],
            extrasaction="ignore"
        )

        writer.writeheader()

        writer.writerows(verified_records)

        for failure in failed_records:
            writer.writerow(failure)

    # Summary
    print("\n========== HABITAT FLAGS SUMMARY ==========")

    print("Total species:", len(species_list))
    print("Successfully verified:", len(verified_records))
    print("Database records updated:", updated)
    print("Failed records:", len(failed_records))

    print(
        "Marine unknown:",
        sum(r["is_marine"] is None for r in verified_records)
    )

    print(
        "Brackish unknown:",
        sum(r["is_brackish"] is None for r in verified_records)
    )

    print(
        "Freshwater unknown:",
        sum(r["is_freshwater"] is None for r in verified_records)
    )

    print("\nReport saved:", REPORT_PATH)
    print("Habitat flag synchronization completed!")


if __name__ == "__main__":
    main()