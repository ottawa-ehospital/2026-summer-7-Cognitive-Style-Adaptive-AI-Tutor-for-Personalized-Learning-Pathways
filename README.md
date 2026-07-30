# 2026-summer-7-Cognitive-Style-Adaptive-AI-Tutor-for-Personalized-Learning-Pathways
2026-summer-7-AI_HealthCare_Placement_Agent
Alison Nandram - 300056006

NOTE: This project requires a .env with the following API keys:
GOOGLE_MAPS_API_KEY= (your google maps key)
OPENAI_API_KEY = (your open AI key)
(OPTIONAL)GEMINI_API_KEY= (your gemini API key)
the gemini api key compatible file is in the test folder, but this project has mostly been debugged and
validated with the open AI key

to create databases
1. grep a .json file from the relevent pro database
2. Pass trhough .json converter
3. pass through geocoder.py
4. update physioAgent.py prompt

NOTE: This project requires a .env with the following API keys:
GOOGLE_MAPS_API_KEY= (your google maps key)
OPENAI_API_KEY = (your open AI key)
(OPTIONAL)GEMINI_API_KEY= (your gemini API key)
the gemini api key compatible file is in the test folder, but this project has mostly been debugged and
validated with the open AI key

to create databases
1. grep a .json file from the relevent pro database
2. Pass trhough .json converter
3. pass through geocoder.py
4. update physioAgent.py prompt


---


````markdown
# Ontario Healthcare Navigation AI

An AI-powered healthcare navigation assistant that helps users find appropriate community healthcare providers across Ontario based on their location, healthcare needs, and insurance coverage.

The system combines a conversational AI agent with verified practitioner databases and geospatial search to reduce the cognitive burden of navigating Ontario's fragmented healthcare system.

---

## Features

- 🤖 Conversational AI interface
- 📍 Location-aware provider recommendations
- 🗺️ Google Maps geocoding and distance calculations
- 🏥 Support for public (OHIP) and private care pathways
- ✅ Verified practitioners from regulatory college databases
- 📏 Distance-based ranking of nearby providers
- 💬 Structured JSON API for frontend integration
- 📊 Benchmarking framework for performance evaluation

---

## Supported Healthcare Professions

Current implementation includes:

- Physiotherapy
- Dietetics
- Psychology / Psychotherapy

The architecture is designed to easily support additional regulated professions such as:

- Occupational Therapy
- Speech-Language Pathology
- Social Work
- Chiropractic
- Prosthetics / Orthotics
- Audiology
- etc.

---

# System Architecture

```
Web Frontend
      │
      ▼
 FastAPI Backend
      │
      ▼
 Pydantic AI Agent
      │
      ▼
find_closest_medical_services()
      │
      ├────────► Google Geocoding API
      │
      ├────────► Google Distance Matrix API
      │
      ▼
Local Provider Databases
      │
      ▼
Ranked Healthcare Matches
      │
      ▼
JSON Response
```

---

# Repository Structure

```
.
├── server.py                 # FastAPI backend
├── physioAgent.py            # Pydantic AI agent
├── benchmark.py              # Benchmarking framework
├── benchmark_inputs.csv
├── benchmark_results.csv
│
├── frontend/
│
├── data/
│   ├── private_physio.json
│   ├── private_dietitian.json
│   ├── private_psychotherapist.json
│   ├── ohip_physio.json
│   ├── ohip_dietitian.json
│   └── ohip_psychotherapist.json
│
└── README.md
```

---

# Technologies

## Backend

- Python
- FastAPI
- Uvicorn
- Pydantic
- PydanticAI

## AI

- OpenAI GPT models
- Structured Output (Pydantic Models)

## Mapping

- Google Maps Geocoding API
- Google Distance Matrix API

## Frontend

- JavaScript
- HTML/CSS
- REST API

---

# API

## POST

```
/api/chat
```

### Request

```json
{
  "message": "I hurt my shoulder and need a physiotherapist near Ottawa. I have private insurance."
}
```

### Response

```json
{
  "explanation": "Based on your location and insurance, these physiotherapists are likely good matches.",
  "options": [
    {
      "name": "...",
      "address": "...",
      "rating": 4.7,
      "distance_km": 3.1,
      "is_virtual": false
    }
  ]
}
```

---

# AI Workflow

1. User submits a natural language request.
2. FastAPI receives the request.
3. The Pydantic AI agent parses the prompt.
4. The agent determines:
   - healthcare profession
   - insurance type
   - location
5. The agent invokes the provider lookup tool.
6. The lookup tool:
   - geocodes the address
   - searches the appropriate provider database
   - calculates travel distances
   - ranks nearby providers
7. Results are returned as structured JSON.

---

# External APIs

The application uses:

## Google Maps Geocoding API

Used to convert user addresses into geographic coordinates.

Inputs

- Street address

Outputs

- Latitude
- Longitude

---

## Google Distance Matrix API

Used to compute travel distance between the user and candidate providers.

Inputs

- User coordinates
- Provider coordinates

Outputs

- Distance (km)

---

# Provider Databases

Provider databases are stored locally and generated from publicly available regulatory college information.

Each record contains:

```json
{
    "name": "...",
    "address": "...",
    "lat": ...,
    "lng": ...,
    "rating": ...,
    "is_virtual": false
}
```

Separate datasets are maintained for:

- OHIP-funded providers
- Private providers
- Individual professions

---

# Running the Backend

Create a virtual environment:

```bash
python -m venv .venv
```

Activate:

Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the server:

```bash
python server.py
```

or

```bash
uvicorn server:app --reload
```

Server will run at:

```
http://127.0.0.1:8000
```

---

# Benchmarking

The repository includes a benchmarking framework used during system evaluation.

Run:

```bash
python benchmark.py
```

The benchmark:

- loads prompts from `benchmark_inputs.csv`
- queries the AI agent
- records execution time
- evaluates returned providers
- periodically saves results
- exports results to `benchmark_results.csv`

Metrics include:

- response latency
- successful provider identification
- number of returned options
- distance calculations
- error rate

---

# Design Goals

The system was designed around several human factors requirements derived from lived experience research:

- Reduce cognitive burden during provider search
- Present a small number of relevant recommendations
- Support both public and private care pathways
- Recommend geographically appropriate providers
- Use only verified practitioners
- Minimize response latency

---

# Future Work

Planned improvements include:

- Additional healthcare professions
- Improved provider databases
- Better prompt optimization
- Reduced latency
- Hybrid local/cloud language models
- Appointment availability
- Insurance plan compatibility
- Accessibility improvements
- User feedback and recommendation learning

---

# Research Context

This application was developed as part of research investigating AI-assisted healthcare navigation using a Research through Design (RtD) methodology.

The system serves as a functional design artifact demonstrating how autoethnographic findings can be translated into concrete software requirements and implemented as an operational healthcare navigation tool.

---

# License

This project is intended for research and educational purposes.

Healthcare recommendations are informational only and should not be considered medical advice.
````
