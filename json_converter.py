import json


INPUT_FILE = "psycotherapistRawJSON.json"
OUTPUT_FILE = "convertedPsycotherapist.json"


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)


converted = []


for person in data:

    # Build full name
    corporation_name = person.get("corporationName", "").strip()

    if corporation_name:
        name = corporation_name
    else:
        name_parts = [
            person.get("firstName", ""),
            person.get("lastName", "")
        ]

        name = " ".join(
             x.strip()
            for x in name_parts
            if x.strip()
        )


    # Build address
    address_parts = []


    street = " ".join(
        x for x in [
            person.get("streetNumber", ""),
            person.get("streetName", "")
        ]
        if x
    )


    if person.get("unit"):
        street += f" {person['unit']}"


    if street:
        address_parts.append(street)


    city_line = ", ".join(
        x for x in [
            person.get("city", ""),
            person.get("province", "")
        ]
        if x
    )


    if city_line:
        address_parts.append(city_line)


    if person.get("postalCode"):
        address_parts.append(
            person["postalCode"]
        )


    address = " ".join(address_parts)


    converted.append({

        "name": name,

        "address": address,

        "lat": None,

        "lng": None,

        "rating": None,

        "is_virtual": False

    })


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        converted,
        f,
        indent=2,
        ensure_ascii=False
    )


print(
    f"Converted {len(converted)} records"
)