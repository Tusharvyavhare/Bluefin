import requests

OBIS_API = "https://api.obis.org/v3/occurrence"

PARAMS = {
    "size": 100,
    "marine": "true",
    "taxonid": 10194
}


def discover_species():

    print("Connecting to OBIS...")
    print("Discovering marine fish species...\n")

    response = requests.get(
        OBIS_API,
        params=PARAMS,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()
    records = data.get("results", [])

    species = {}

    for record in records:

        scientific_name = record.get("scientificName")
        aphia_id = record.get("aphiaID")
        family = record.get("family")
        genus = record.get("genus")

        if scientific_name and aphia_id:

            species[scientific_name] = {
                "aphiaID": aphia_id,
                "family": family,
                "genus": genus
            }

    print("Records received:", len(records))
    print("Unique species discovered:", len(species))
    print("\nDISCOVERED SPECIES\n")

    for name, details in species.items():

        print("Scientific Name:", name)
        print("Aphia ID:", details["aphiaID"])
        print("Family:", details["family"])
        print("Genus:", details["genus"])
        print("-" * 45)


if __name__ == "__main__":
    try:
        discover_species()

    except Exception as error:
        print("Discovery failed:", error)