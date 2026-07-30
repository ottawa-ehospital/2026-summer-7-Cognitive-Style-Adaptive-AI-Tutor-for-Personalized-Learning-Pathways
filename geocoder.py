import csv
import json
import time
import requests
import os
from dotenv import load_dotenv
from urllib.parse import quote

# ===========================
# Configuration
# ===========================

load_dotenv()

API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

INPUT_FILE = "convertedPsycotherapist.json"
OUTPUT_FILE = "geocodedPsycotherapist.json"

BASE_URL = "https://geocode.googleapis.com/v4/geocode/address/"


# ===========================
# Google Geocoder
# ===========================

def get_coordinates(address):

    url = BASE_URL + quote(address)

    headers = {
        "X-Goog-Api-Key": API_KEY
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=20
        )

        data = response.json()

        if response.status_code == 200 and data.get("results"):

            location = data["results"][0]["location"]

            return {
                "lat": location["latitude"],
                "lng": location["longitude"]
            }

        print(f"NO RESULT: {address}")

    except Exception as e:
        print(f"Error geocoding {address}: {e}")

    return {
        "lat": None,
        "lng": None
    }


# ===========================
# Address Builder
# ===========================

def build_address(person):

    address = person.get(
    "address",
    ""
    ).strip()   

    if not address:
        return ""


    address = (
        address
        .replace("\n", ", ")
        .replace("\r", "")
    )


    if "CAN" not in address.upper():

        address += ", Canada"


    return address


# ===========================
# Save JSON Progress
# ===========================

def save_progress(data):

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("Saved progress")


# ===========================
# Load CSV
# ===========================

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)


print(f"Total records: {len(data)}")


# ===========================
# Create Unique Address Map
# ===========================

address_map = {}


for person in data:

    address = build_address(person)


    if not address:
        continue


    normalized = (
        address
        .lower()
        .replace(" ", "")
    )


    if normalized not in address_map:

        address_map[normalized] = {
            "original": address
        }



print(
    f"Unique addresses: {len(address_map)}"
)

print(
    f"Duplicates removed: "
    f"{len(data)-len(address_map)}"
)



# ===========================
# Geocode
# ===========================

total = len(address_map)


for i, (key, item) in enumerate(address_map.items()):


    address = item["original"]


    coords = get_coordinates(address)


    print(
        f"{i+1}/{total} | "
        f"Lat: {coords['lat']} | "
        f"Lng: {coords['lng']} | "
        f"{address}"
    )


    # Apply coordinates
    for person in data:


        person_address = build_address(person)


        person_key = (
            person_address
            .lower()
            .replace(" ", "")
        )


        if person_key == key:

            person["lat"] = coords["lat"]
            person["lng"] = coords["lng"]



    if (i + 1) % 100 == 0:

        save_progress(data)

        print(
            f"Saved after {i+1} addresses"
        )


    time.sleep(0.05)



# ===========================
# Final Save
# ===========================

save_progress(data)


print("Done!")