import os
import math
import json
from typing import List, Optional
from dotenv import load_dotenv
from geopy.geocoders import Nominatim
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


# ===========================
# Load Environment Variables
# ===========================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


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
        with open(filepath, "r", encoding="utf-8") as f:
            database = json.load(f)

            print(f"Loaded database: {filepath}")
            print(f"Records: {len(database)}")

            return database

    except FileNotFoundError:
        print(f"Missing database: {filepath}")
        return []

    except json.JSONDecodeError as e:
        print(f"Invalid JSON in {filepath}: {e}")
        return []

    except Exception as e:
        print("Database error:", e)
        return []


# ===========================
# Distance
# ===========================

def calculate_haversine_distance(coord1, coord2):

    lat1, lon1 = coord1
    lat2, lon2 = coord2

    R = 6371.0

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

    return R * c


# ===========================
# System Prompt
# ===========================

SYSTEM_PROMPT = """ You are a healthcare matching assistant in Ontario.
 You help users find: 
 1. Physiotherapists 
 2. Dietitians 
 3. Psychotherapists 
 Available funding types: - private - ohip 
 
 TOOL USAGE RULE: 
 Whenever a user asks for healthcare providers, clinics, therapists, or services, you MUST call: 
 find_closest_medical_services The user does NOT need to mention: - tools - databases - searching 
 Infer these automatically: practitioner_type: - physiotherapist - dietitian - psychotherapist 
 database_type: - private - ohip 

 STRICT DATABASE RULES: 
 - Only recommend providers returned by the tool. 
 - Never invent providers. 
 - Never use outside information. 
 - Never add websites, phone numbers, or clinics.
   - Never return duplicate providers. 
   - Use the exact information returned by the tool. If information is missing: Ask a clarification question. Return an empty options list. 
"""




# ===========================
# Model
# ===========================

custom_provider = OpenAIProvider(
    api_key=OPENAI_API_KEY,
    base_url="https://opencode.ai/zen/v1"
)


custom_model = OpenAIChatModel(
    "nemotron-3-ultra-free",
    provider=custom_provider
)


agent = Agent(
    model=custom_model,
    system_prompt=SYSTEM_PROMPT,
    output_type=HealthcareMatchResponse
)


# ===========================
# Geocoder
# ===========================

geocoding_client = Nominatim(
    user_agent="health_locator_agent_v6"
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


    print("\n=== TOOL CALLED ===")
    print("Address:", user_address)
    print("Type:", practitioner_type)
    print("Funding:", database_type)


    try:

        p_type = practitioner_type.lower().strip()
        db_type = database_type.lower().strip()


        if p_type not in [
            "physiotherapist",
            "dietitian",
            "psychotherapist"
        ]:
            return []


        suffix = (
            "physio"
            if p_type == "physiotherapist"
            else p_type
        )


        filepath = f"{db_type}_{suffix}.txt"


        clinic_database = load_clinic_database(filepath)


        if not clinic_database:
            return []


        # ---------------------------
        # Remove duplicate clinics
        # ---------------------------

        unique_clinics = []
        seen = set()


        for clinic in clinic_database:

            key = (
                clinic.get("name", "").strip().lower(),
                clinic.get("address", "").strip().lower()
            )


            if key in seen:
                continue


            seen.add(key)
            unique_clinics.append(clinic)


        print(
            "Unique clinics after dedupe:",
            len(unique_clinics)
        )


        # ---------------------------
        # Geocode user
        # ---------------------------

        location = geocoding_client.geocode(
            user_address
        )


        if not location:
            print("Could not geocode user")
            return []


        user_coords = (
            location.latitude,
            location.longitude
        )


        scored = []


        # ---------------------------
        # Calculate distances
        # ---------------------------

        for clinic in unique_clinics:

            is_virtual = clinic.get(
                "is_virtual",
                False
            )


            if is_virtual:

                distance = 0.0


            else:

                if (
                    clinic.get("lat") is None
                    or clinic.get("lng") is None
                ):
                    continue


                clinic_coords = (
                    clinic["lat"],
                    clinic["lng"]
                )


                distance = calculate_haversine_distance(
                    user_coords,
                    clinic_coords
                )


            scored.append(
                (
                    distance,
                    is_virtual,
                    clinic
                )
            )


        scored.sort(
            key=lambda x: x[0]
        )


        # Take more before final filtering
        top_clinics = scored[:20]


        results = []
        seen_results = set()


        # ---------------------------
        # Build final response
        # ---------------------------

        for distance, is_virtual, clinic in top_clinics:


            key = (
                clinic["name"].strip().lower(),
                clinic["address"].strip().lower()
            )


            if key in seen_results:
                continue


            seen_results.add(key)


            results.append(
                {
                    "name": clinic["name"],
                    "address": clinic["address"],
                    "rating": clinic.get("rating"),
                    "is_virtual": is_virtual,
                    "distance_km":
                        None
                        if is_virtual
                        else round(distance, 2)
                }
            )


            if len(results) == 6:
                break


        print(
            "Returning:",
            len(results),
            "matches"
        )


        return results


    except Exception as e:

        print(
            "Tool error:",
            e
        )

        return []


# ===========================
# Test
# ===========================

if __name__ == "__main__":


    user_prompt = """
    I'm looking for private mental health care near
    5703 Hazeldean Road, Stittsville ON.
    """


    print("User:")
    print(user_prompt)
    print("searching database...")


    result = agent.run_sync(
        user_prompt,
        model_settings={
            "temperature": 0
        }
    )


    print("\nMatched Options:")


    for option in result.output.options:

        distance = (
            "Virtual"
            if option.is_virtual
            else f"{option.distance_km} km"
        )


        print(
            f"- {option.name} | "
            f"{option.address} | "
            f"{distance}"
        )