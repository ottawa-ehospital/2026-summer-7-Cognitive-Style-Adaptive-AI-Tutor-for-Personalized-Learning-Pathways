import csv
import random


cities = [
    "Ottawa",
    "Toronto",
    "Kingston",
    "London",
    "Hamilton",
    "Brampton",
    "Mississauga",
    "Burlington",
    "Barrie",
    "Guelph",
    "Oshawa",
    "Windsor",
    "Sudbury",
    "Thunder Bay"
]


services = [
    "physiotherapist",
    "dietitian",
    "psychotherapist"
]


funding = [
    "private",
    "OHIP"
]


templates = [

    "I'm looking for a {funding} {service} near {city} Ontario.",

    "I need a {funding} {service} close to {city} Ontario.",

    "Find me a {funding} {service} around {city}.",

    "Can you help me locate a {funding} {service} in {city}?",

    "Looking for {funding} healthcare support from a {service} near {city}."

]


OUTPUT = "benchmark_inputs.csv"


with open(
    OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as f:


    writer = csv.writer(f)

    writer.writerow(
        ["prompt"]
    )


    for i in range(1000):

        prompt = random.choice(
            templates
        ).format(

            funding=random.choice(funding),

            service=random.choice(services),

            city=random.choice(cities)

        )


        writer.writerow(
            [prompt]
        )


print(
    "Created 1000 benchmark inputs"
)