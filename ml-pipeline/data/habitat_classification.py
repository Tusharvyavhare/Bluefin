import time
import sys
from pathlib import Path
import requests

from sqlalchemy import text

# Add Bluefin project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db_connection import engine

WORMS_API = "https://www.marinespecies.org/rest"

def classify_habitat(record):

    marine = record.get("isMarine")
    brackish = record.get("isBrackish")
    freshwater = record.get("isFreshwater")

    habitats = []

    if marine == 1:
        habitats.append("Marine")

    if brackish == 1:
        habitats.append("Brackish")

    if freshwater == 1:
        habitats.append("Freshwater")

    if not habitats:
        return "Unknown"

    return " and ".join(habitats)


def main():

    with engine.connect() as conn:

        species = conn.execute(text("""
            SELECT id, scientific_name, aphia_id
            FROM fish_species
            WHERE habitat IS NULL OR TRIM(habitat) = ''
            ORDER BY scientific_name
        """)).mappings().all()

    print("Species requiring classification:", len(species))

    updated = 0
    unknown = 0
    failed = 0

    for item in species:

        name = item["scientific_name"]
        aphia_id = item["aphia_id"]

        print("\nChecking:", name)

        url = f"{WORMS_API}/AphiaRecordByAphiaID/{aphia_id}"

        try:

            response = requests.get(url, timeout=30)
            response.raise_for_status()

            record = response.json()

            if not isinstance(record, dict):
                print("Invalid WoRMS response")
                failed += 1
                continue

            if record.get("rank", "").lower() != "species":
                print("Rejected: Not a species")
                failed += 1
                continue

            if record.get("AphiaID") != aphia_id:
                print("Rejected: Aphia ID mismatch")
                failed += 1
                continue

            if record.get("status", "").lower() != "accepted":
                print("Rejected: Taxon is not accepted")
                failed += 1
                continue

            habitat = classify_habitat(record)

            if habitat == "Unknown":
                unknown += 1
                print("Habitat information unavailable")
                continue

            with engine.begin() as conn:

                conn.execute(
                    text("""
                        UPDATE fish_species
                        SET habitat = :habitat
                        WHERE id = :species_id
                          AND (habitat IS NULL OR TRIM(habitat) = '')
                    """),
                    {
                        "habitat": habitat,
                        "species_id": item["id"]
                    }
                )

            updated += 1

            print("Verified habitat:", habitat)

            time.sleep(0.3)

        except Exception as error:

            failed += 1
            print("Error:", error)

    print("\n========== SUMMARY ==========")
    print("Successfully classified:", updated)
    print("Unknown habitats:", unknown)
    print("Failed records:", failed)
    print("Habitat classification completed!")


if __name__ == "__main__":
    main()