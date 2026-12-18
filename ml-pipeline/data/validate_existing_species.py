from pathlib import Path
import os
import requests

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

database_url = URL.create(
    "postgresql+psycopg",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "bluefin_db")
)

engine = create_engine(database_url, pool_pre_ping=True)

WORMS_API = (
    "https://www.marinespecies.org/rest/"
    "AphiaRecordsByName"
)


def validate_species(name):

    url = f"{WORMS_API}/{requests.utils.quote(name, safe='')}"

    response = requests.get(
        url,
        params={
            "marine_only": "false",
            "like": "false"
        },
        timeout=30
    )

    response.raise_for_status()

    records = response.json()

    if not records:
        print("No WoRMS match found:", name)
        return None

    for record in records:

        worms_name = record.get("scientificname", "")

        rank = record.get("rank", "").lower()

        status = record.get("status", "").lower()

        # Exact accepted species match
        if (
            worms_name.lower() == name.lower()
            and rank == "species"
            and status == "accepted"
        ):
            return record

    print("No exact accepted species match:", name)

    return None


def main():

    with engine.begin() as connection:

        species_list = connection.execute(
            text("""
                SELECT id, scientific_name
                FROM fish_species
                WHERE aphia_id IS NULL
            """)
        ).mappings().all()

        for species in species_list:

            name = species["scientific_name"]

            print("\nChecking:", name)

            record = validate_species(name)

            if not record:
                print("No exact accepted species match found.")
                continue

            connection.execute(
                text("""
                    UPDATE fish_species
                    SET
                        aphia_id = :aphia_id,
                        taxon_rank = 'Species',
                        family = :family,
                        genus = :genus
                    WHERE id = :id
                """),
                {
                    "aphia_id": record["AphiaID"],
                    "family": record.get("family"),
                    "genus": record.get("genus"),
                    "id": species["id"]
                }
            )

            print("Verified:", record["scientificname"])
            print("Aphia ID:", record["AphiaID"])
            print("Family:", record.get("family"))


if __name__ == "__main__":
    main()