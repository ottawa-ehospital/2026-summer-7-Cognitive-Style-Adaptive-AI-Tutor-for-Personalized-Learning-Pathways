import os
import math
import json
import time
from typing import List, Optional, Tuple

import requests
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


# ===========================
# Timing tracker for benchmark
# ===========================

TOOL_CALLED_TIME = None


# ===========================
# Load Environment Variables
# ===========================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")

GOOGLE_GEOCODING_URL = (
    "https://maps.googleapis.com/maps/api/geocode/json"
)

google_maps_session = requests.Session()

print(
    "physioAgent2 loaded with Google Geocoding API:",
    GOOGLE_GEOCODING_URL
)


# ===========================
# Response Schemas
# ===========================

class HealthcareOption(BaseModel):
    name: str
    address: str
    rating: Optional[float] = None
    is_virtual: bool
    distance_km: Optional[float] = None


class HealthcareMatchResponse(BaseModel):
    explanation: str
    options: List[HealthcareOption]


# ===========================
# Database Loading
# ===========================

def load_clinic_database(filepath: str) -> list:
    try:
        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as f:
            database = json.load(f)

        print(f"Loaded database: {filepath}")
        print(f"Records: {len(database)}")

        return database

    except Exception as e:
        print(
            "Database error:",
            repr(e)
        )

        return []


# ===========================
# Google Maps Geocoding
# ===========================

def geocode_address_with_google(
    address: str,
    timeout_seconds: float = 20.0
) -> Tuple[float, float]:

    if not GOOGLE_MAPS_API_KEY:
        raise RuntimeError(
            "GOOGLE_MAPS_API_KEY is not set in the .env file."
        )

    cleaned_address = str(address).strip()

    if not cleaned_address:
        raise ValueError(
            "The user address cannot be empty."
        )

    response = google_maps_session.get(
        GOOGLE_GEOCODING_URL,
        params={
            "address": cleaned_address,
            "region": "ca",
            "key": GOOGLE_MAPS_API_KEY
        },
        timeout=timeout_seconds
    )

    response.raise_for_status()

    data = response.json()
    status = data.get("status")

    if status == "ZERO_RESULTS":
        raise ValueError(
            f"Google could not geocode: {cleaned_address}"
        )

    if status != "OK":
        raise RuntimeError(
            "Google Geocoding API error "
            f"({status}): "
            f"{data.get('error_message', 'No message returned')}"
        )

    results = data.get("results", [])

    if not results:
        raise RuntimeError(
            "Google returned no geocoding results."
        )

    location = (
        results[0]
        .get("geometry", {})
        .get("location", {})
    )

    latitude = location.get("lat")
    longitude = location.get("lng")

    if latitude is None or longitude is None:
        raise RuntimeError(
            "Google returned no latitude or longitude."
        )

    print(
        "Google geocoded:",
        results[0].get(
            "formatted_address",
            cleaned_address
        )
    )

    return (
        float(latitude),
        float(longitude)
    )


# ===========================
# Distance
# ===========================

def calculate_haversine_distance(
    coord1: Tuple[float, float],
    coord2: Tuple[float, float]
) -> float:

    lat1, lon1 = coord1
    lat2, lon2 = coord2

    radius_km = 6371.0

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(math.radians(lat1))
        *
        math.cos(math.radians(lat2))
        *
        math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )

    return radius_km * c


# ===========================
# System Prompt
# ===========================

SYSTEM_PROMPT = """

You are a healthcare matching assistant in Ontario.

You help users find:
1. Physiotherapists
2. Dietitians
3. Psychotherapists

Available funding types:
- private
- ohip

Whenever users ask for healthcare providers,
you MUST call:

find_closest_medical_services

Infer:

practitioner_type:
- physiotherapist
- dietitian
- psychotherapist

database_type:
- private
- ohip

Only recommend providers returned by the tool.

Never invent providers.

Never return duplicates.

"""


# ===========================
# Model
# ===========================

custom_provider = OpenAIProvider(
    api_key=OPENAI_API_KEY,
    base_url="https://opencode.ai/zen/v1"
)

custom_model = OpenAIChatModel(
    "gpt-5-nano",
    provider=custom_provider
)

agent = Agent(
    model=custom_model,
    system_prompt=SYSTEM_PROMPT,
    output_type=HealthcareMatchResponse
)


# ===========================
# Search Tool
# ===========================

@agent.tool
def find_closest_medical_services(
    ctx: RunContext,
    user_address: str,
    practitioner_type: str,
    database_type: str
) -> list:

    global TOOL_CALLED_TIME

    print("=== TOOL CALLED ===")

    TOOL_CALLED_TIME = time.perf_counter()

    print("Address:", user_address)
    print("Type:", practitioner_type)
    print("Funding:", database_type)

    try:
        p_type = (
            practitioner_type
            .lower()
            .strip()
        )

        db_type = (
            database_type
            .lower()
            .strip()
        )

        suffix = (
            "physio"
            if p_type == "physiotherapist"
            else p_type
        )

        filepath = f"{db_type}_{suffix}.txt"

        clinics = load_clinic_database(
            filepath
        )

        unique = []
        seen = set()

        for clinic in clinics:
            name = str(
                clinic.get("name", "")
            ).strip()

            address = str(
                clinic.get("address", "")
            ).strip()

            if not name or not address:
                continue

            key = (
                name.lower(),
                address.lower()
            )

            if key not in seen:
                seen.add(key)
                unique.append(clinic)

        print(
            "Unique clinics after dedupe:",
            len(unique)
        )

        user_coords = geocode_address_with_google(
            user_address
        )

        scored = []

        for clinic in unique:
            if clinic.get(
                "is_virtual",
                False
            ):
                distance = 0.0

            else:
                latitude = clinic.get("lat")
                longitude = clinic.get("lng")

                if latitude is None or longitude is None:
                    continue

                try:
                    clinic_coords = (
                        float(latitude),
                        float(longitude)
                    )

                except (TypeError, ValueError):
                    continue

                distance = calculate_haversine_distance(
                    user_coords,
                    clinic_coords
                )

            scored.append(
                (
                    distance,
                    clinic
                )
            )

        scored.sort(
            key=lambda item: item[0]
        )

        results = []

        for distance, clinic in scored:
            results.append({
                "name":
                    clinic["name"],

                "address":
                    clinic["address"],

                "rating":
                    clinic.get("rating"),

                "is_virtual":
                    clinic.get(
                        "is_virtual",
                        False
                    ),

                "distance_km":
                    round(
                        distance,
                        2
                    )
            })

            if len(results) == 6:
                break

        print(
            "Returning:",
            len(results),
            "matches"
        )

        return results

    except requests.HTTPError as e:
        print(
            "Google Geocoding HTTP error:",
            repr(e)
        )

        if e.response is not None:
            print(
                "Google response:",
                e.response.text
            )

        return []

    except requests.RequestException as e:
        print(
            "Google Geocoding request error:",
            repr(e)
        )

        return []

    except Exception as e:
        print(
            "Tool error:",
            repr(e)
        )

        return []