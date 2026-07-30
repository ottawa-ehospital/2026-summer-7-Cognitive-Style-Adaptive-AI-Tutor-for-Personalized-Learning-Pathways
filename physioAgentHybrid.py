import os
import threading
import math
import json
from functools import lru_cache
from typing import List, Optional, Literal

from dotenv import load_dotenv
from geopy.geocoders import Nominatim
from pydantic import BaseModel, Field
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


# ===========================
# Load Environment Variables
# ===========================

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# ===========================
# Types and Schemas
# ===========================

PractitionerType = Literal[
    "physiotherapist",
    "dietitian",
    "psychotherapist",
]

DatabaseType = Literal[
    "private",
    "ohip",
]

TurnIntent = Literal[
    "search",
    "general_question",
    "show_previous_results",
    "cancel_search",
]


class HealthcareOption(BaseModel):
    name: str
    address: str
    rating: Optional[float] = None
    is_virtual: bool
    distance_km: Optional[float] = None


class HealthcareMatchResponse(BaseModel):
    explanation: str
    options: List[HealthcareOption] = Field(default_factory=list)


class ConversationState(BaseModel):
    practitioner_type: Optional[PractitionerType] = None
    database_type: Optional[DatabaseType] = None
    user_address: Optional[str] = None

    # True while the assistant is collecting fields for a search.
    search_pending: bool = False

    # Prevents the same search from running repeatedly.
    last_search_signature: Optional[str] = None

    # Retains the most recent results for follow-up questions.
    last_options: List[HealthcareOption] = Field(default_factory=list)

    @property
    def ready_to_search(self) -> bool:
        return (
            self.search_pending
            and self.practitioner_type is not None
            and self.database_type is not None
            and self.user_address is not None
        )

    def search_signature(self) -> Optional[str]:
        if not (
            self.practitioner_type
            and self.database_type
            and self.user_address
        ):
            return None

        return "|".join(
            [
                self.practitioner_type,
                self.database_type,
                self.user_address.strip().lower(),
            ]
        )


class ParsedUserTurn(BaseModel):
    """
    Structured interpretation of one user message.

    This agent output is used only to update conversation state.
    It never contains provider-search results.
    """

    intent: TurnIntent

    # The parser should infer the most likely practitioner from the
    # user's stated problem, goal, symptoms, or requested form of care.
    practitioner_type: Optional[PractitionerType] = None

    # Confidence describes how clearly the user's statement maps to one
    # supported practitioner category.
    care_type_confidence: Literal[
        "high",
        "medium",
        "low",
        "not_applicable",
    ] = "not_applicable"

    # True only when the user's statement is too vague or genuinely
    # overlaps multiple supported practitioner categories.
    care_type_clarification_needed: bool = False

    # A contextual care-type question generated only when clarification
    # is necessary. Leave null when a care type can reasonably be inferred.
    care_type_clarification_question: Optional[str] = None

    # Other values explicitly supplied or unambiguously selected.
    database_type: Optional[DatabaseType] = None
    user_address: Optional[str] = None

    # True when the user is beginning or continuing a provider search.
    continue_search: bool = False

    # A concise answer only when intent="general_question".
    # It must not contain provider recommendations.
    general_reply: Optional[str] = None


# ===========================
# Input-Parsing Agent
# ===========================

PARSER_PROMPT = """
You are the input-understanding agent for an Ontario healthcare provider
locator.

You have NO tools and CANNOT search provider databases. Your job is to:
1. understand the user's intent;
2. infer the most appropriate supported care type from the user's stated
   problem, symptoms, goals, or requested service;
3. extract funding type and location;
4. identify the rare cases where a clarification is genuinely required.

Supported practitioner types:
- physiotherapist
- dietitian
- psychotherapist

Supported funding types:
- private
- ohip

Return a ParsedUserTurn.

INTENT RULES

Use intent="search" when:
- the user asks to find, locate, show, recommend, or search for care;
- the user describes a care need while looking for help or a provider;
- the user answers a clarification question for a search already marked
  search_pending=true;
- the user changes a search parameter after a completed search and expects
  updated provider results.

Use intent="show_previous_results" when:
- the user asks to see, repeat, compare, or identify something from results
  already returned;
- no new search parameter is requested.

Use intent="cancel_search" when:
- the user explicitly cancels or abandons the pending search.

Use intent="general_question" when:
- the user asks how the locator works;
- the user asks which categories or funding types are supported;
- the user discusses healthcare without asking for help locating care.

CARE-TYPE INFERENCE RULE

Infer the most likely practitioner type from the meaning of the user's
statement. The user does not need to name the profession.

Infer physiotherapist when the primary need concerns:
- back, neck, joint, muscle, or movement-related pain;
- a strain, sprain, sports injury, or physical injury;
- mobility, walking, movement, balance, strength, or physical function;
- recovery after surgery, immobilization, or injury;
- physical rehabilitation or return to activity.

Infer dietitian when the primary need concerns:
- nutrition, diet, meal planning, or dietary adequacy;
- nutrient deficiency or nutritional deficiency;
- food allergies, intolerances, dietary restrictions, or special diets;
- weight-management nutrition;
- digestive concerns specifically framed as a food or nutrition issue;
- improving eating patterns or obtaining nutritional guidance.

Infer psychotherapist when the primary need concerns:
- mental health care;
- anxiety, depression, stress, trauma, grief, burnout, or emotional distress;
- counselling, talk therapy, emotional support, or coping;
- relationship or behavioural concerns framed as a mental-health issue.

Use the user's primary requested outcome, not every condition mentioned.

Examples:
- "I need help recovering movement after a back injury"
  -> physiotherapist
- "My back injury was caused by nutritional deficiency, and I need help
   rebuilding strength and mobility"
  -> physiotherapist
- "I developed a nutritional deficiency and need help improving my diet"
  -> dietitian
- "I need private mental health care"
  -> psychotherapist
- "I have anxiety and want someone to talk to"
  -> psychotherapist
- "I need help with meals because I have several food restrictions"
  -> dietitian

INFER RATHER THAN CLARIFY

Do not ask the user to choose among professional titles when one category
is the clear or most reasonable match.

Set:
- care_type_confidence="high" when the statement clearly maps to one type;
- care_type_confidence="medium" when one type is still the best reasonable
  match despite some general wording.

For both high and medium confidence:
- populate practitioner_type;
- set care_type_clarification_needed=false;
- leave care_type_clarification_question=null.

CLARIFY ONLY WHEN NECESSARY

Leave practitioner_type null and set care_type_clarification_needed=true
only when:
- the message is too vague to identify any care domain, such as
  "I need therapy" or "I need a healthcare provider";
- two or more supported care types are equally central to the user's stated
  goal;
- choosing one type would materially risk searching the wrong database.

When clarification is necessary, write one short contextual question that
distinguishes the plausible care types.

Examples:
- "I need therapy."
  -> Ask whether they need physical rehabilitation or mental-health support.
- "I need help with an eating disorder."
  -> Ask whether they are currently seeking nutritional support or
     psychotherapy.
- "I have back pain and serious dietary problems and need help with both."
  -> Ask which need they want to search for first.

Do not ask a care-type clarification merely because the user did not name
a professional title.

FUNDING EXTRACTION

- "OHIP", "OHIP-funded", "covered by OHIP" -> ohip
- "private", "private insurance", "out of pocket" -> private
- vague references to insurance or affordability are not enough

LOCATION EXTRACTION

- Preserve the user's city, postal code, intersection, or address as text.
- Do not invent, normalize, or expand a location.
- If the user answers a pending location question with a short place name
  such as "Ottawa", extract it as user_address.

MULTI-TURN RULES

The current state contains information collected on earlier turns.
Do not repeat existing state values unless the latest message confirms or
changes them.

When search_pending=true, a short response may supply a missing field:
- "psychotherapist"
- "private"
- "K1N 6N5"

In that case, use intent="search" and continue_search=true.

GENERAL REPLY RULES

For intent="general_question", write one concise general_reply.
Do not name, invent, or recommend any provider.
For all other intents, general_reply must be null.

OUTPUT CONSISTENCY RULES

If practitioner_type is not null:
- care_type_clarification_needed must be false;
- care_type_clarification_question must be null;
- care_type_confidence must be high or medium.

If care_type_clarification_needed is true:
- practitioner_type must be null;
- care_type_confidence must be low;
- care_type_clarification_question must contain one concise question.

If care type is irrelevant to the intent:
- use care_type_confidence="not_applicable".
"""


custom_provider = OpenAIProvider(
    api_key=OPENAI_API_KEY,
    base_url="https://opencode.ai/zen/v1",
)

custom_model = OpenAIChatModel(
    "nemotron-3-ultra-free",
    provider=custom_provider,
)

parser_agent = Agent(
    model=custom_model,
    system_prompt=PARSER_PROMPT,

    # PromptedOutput keeps this as a normal text/JSON response rather than
    # exposing an internal final-result tool to the model.
    output_type=PromptedOutput(ParsedUserTurn),
)


# ===========================
# Cached Database Loading
# ===========================

@lru_cache(maxsize=12)
def load_clinic_database(filepath: str) -> tuple:
    """
    Load each database only once per Python process.
    """

    try:
        with open(filepath, "r", encoding="utf-8") as file:
            database = json.load(file)

        print(f"Loaded database: {filepath}")
        print(f"Records: {len(database)}")
        return tuple(database)

    except FileNotFoundError:
        print(f"Missing database: {filepath}")
        return tuple()

    except json.JSONDecodeError as exc:
        print(f"Invalid JSON in {filepath}: {exc}")
        return tuple()

    except Exception as exc:
        print("Database error:", exc)
        return tuple()


# ===========================
# Distance and Geocoding
# ===========================

def calculate_haversine_distance(coord1, coord2) -> float:
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    radius_km = 6371.0

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return radius_km * c


geocoding_client = Nominatim(
    user_agent="health_locator_parser_agent_v1",
    timeout=5,
)


@lru_cache(maxsize=256)
def geocode_address(user_address: str) -> Optional[tuple]:
    """
    Cache successful and unsuccessful geocoding results.
    """

    location = geocoding_client.geocode(user_address.strip())

    if not location:
        return None

    return location.latitude, location.longitude


# ===========================
# Direct Provider Search
# ===========================

def find_closest_medical_services(
    user_address: str,
    practitioner_type: PractitionerType,
    database_type: DatabaseType,
) -> List[HealthcareOption]:
    """
    A normal Python function, not an agent tool.

    The parsing agent cannot access this function. The application calls
    it directly only after all required search fields are present.
    """

    print("\n=== DIRECT PROVIDER SEARCH EXECUTED ===")
    print("Address:", user_address)
    print("Type:", practitioner_type)
    print("Funding:", database_type)

    try:
        suffix = (
            "physio"
            if practitioner_type == "physiotherapist"
            else practitioner_type
        )

        filepath = f"{database_type}_{suffix}.txt"
        clinic_database = load_clinic_database(filepath)

        if not clinic_database:
            return []

        unique_clinics = []
        seen = set()

        for clinic in clinic_database:
            key = (
                clinic.get("name", "").strip().lower(),
                clinic.get("address", "").strip().lower(),
            )

            if key in seen:
                continue

            seen.add(key)
            unique_clinics.append(clinic)

        print("Unique clinics after dedupe:", len(unique_clinics))

        user_coords = geocode_address(user_address)

        if user_coords is None:
            print("Could not geocode user")
            return []

        scored = []

        for clinic in unique_clinics:
            is_virtual = bool(clinic.get("is_virtual", False))

            if is_virtual:
                distance = 0.0
            else:
                latitude = clinic.get("lat")
                longitude = clinic.get("lng")

                if latitude is None or longitude is None:
                    continue

                distance = calculate_haversine_distance(
                    user_coords,
                    (latitude, longitude),
                )

            scored.append((distance, is_virtual, clinic))

        scored.sort(key=lambda item: item[0])

        results: List[HealthcareOption] = []
        seen_results = set()

        for distance, is_virtual, clinic in scored[:20]:
            key = (
                clinic.get("name", "").strip().lower(),
                clinic.get("address", "").strip().lower(),
            )

            if key in seen_results:
                continue

            seen_results.add(key)

            results.append(
                HealthcareOption(
                    name=clinic.get("name", ""),
                    address=clinic.get("address", ""),
                    rating=clinic.get("rating"),
                    is_virtual=is_virtual,
                    distance_km=(
                        None if is_virtual else round(distance, 2)
                    ),
                )
            )

            if len(results) == 6:
                break

        print("Returning:", len(results), "matches")
        return results

    except Exception as exc:
        print("Search error:", exc)
        return []


# ===========================
# State Management
# ===========================

def update_state_from_parsed_turn(
    parsed: ParsedUserTurn,
    state: ConversationState,
) -> None:
    """
    Apply only fields extracted from the latest message.
    Existing values remain in state when the parser returns null.
    """

    if parsed.intent == "cancel_search":
        state.search_pending = False
        return

    if parsed.intent == "search" or parsed.continue_search:
        state.search_pending = True

    if parsed.practitioner_type is not None:
        state.practitioner_type = parsed.practitioner_type

    if parsed.database_type is not None:
        state.database_type = parsed.database_type

    if parsed.user_address is not None:
        cleaned_address = parsed.user_address.strip()

        if cleaned_address:
            state.user_address = cleaned_address


def first_missing_question(
    state: ConversationState,
    parsed: Optional[ParsedUserTurn] = None,
) -> str:
    if state.practitioner_type is None:
        if (
            parsed is not None
            and parsed.care_type_clarification_needed
            and parsed.care_type_clarification_question
        ):
            return parsed.care_type_clarification_question

        return (
            "Could you briefly describe the type of help you are "
            "looking for?"
        )

    if state.database_type is None:
        return "Are you looking for private or OHIP-funded care?"

    if state.user_address is None:
        return "What city, postal code, or address should I search near?"

    return "What information should I use for the search?"


# ===========================
# Main Orchestration
# ===========================

def run_healthcare_assistant(
    user_prompt: str,
    state: ConversationState,
) -> HealthcareMatchResponse:
    """
    Exactly one parser-agent call per user message.

    After parsing:
    - clarification is generated locally;
    - provider searching is executed directly in Python;
    - previous results can be reused without searching;
    - no search tool is exposed to the agent.
    """

    parser_input = f"""
CURRENT STATE:
{state.model_dump_json(indent=2)}

LATEST USER MESSAGE:
{user_prompt}
"""

    try:
        parser_result = parser_agent.run_sync(
            parser_input,
            model_settings={
                "temperature": 0,
            },
        )

        parsed = parser_result.output

    except Exception as exc:
        print("Parser agent error:", exc)

        return HealthcareMatchResponse(
            explanation=(
                "I could not interpret that request. Please state the "
                "practitioner type, funding type, or location again."
            ),
            options=[],
        )

    print("\n=== PARSED USER TURN ===")
    print(parsed.model_dump_json(indent=2))

    update_state_from_parsed_turn(parsed, state)

    if parsed.intent == "cancel_search":
        return HealthcareMatchResponse(
            explanation="The pending provider search has been cancelled.",
            options=[],
        )

    if parsed.intent == "show_previous_results":
        if state.last_options:
            return HealthcareMatchResponse(
                explanation="Here are the current search results.",
                options=state.last_options,
            )

        return HealthcareMatchResponse(
            explanation="There are no previous search results to show.",
            options=[],
        )

    if state.search_pending and not state.ready_to_search:
        return HealthcareMatchResponse(
            explanation=first_missing_question(state, parsed),
            options=[],
        )

    if state.ready_to_search:
        signature = state.search_signature()

        if signature == state.last_search_signature:
            state.search_pending = False

            return HealthcareMatchResponse(
                explanation=(
                    "Those are already the current results for that "
                    "practitioner, funding type, and location."
                ),
                options=state.last_options,
            )

        options = find_closest_medical_services(
            user_address=state.user_address,
            practitioner_type=state.practitioner_type,
            database_type=state.database_type,
        )

        state.last_search_signature = signature
        state.last_options = options
        state.search_pending = False

        if not options:
            return HealthcareMatchResponse(
                explanation=(
                    "I could not find matching providers for that "
                    "search. You can change the practitioner type, "
                    "funding type, or location."
                ),
                options=[],
            )

        return HealthcareMatchResponse(
            explanation=(
                f"I found {len(options)} matching provider"
                f"{'' if len(options) == 1 else 's'}."
            ),
            options=options,
        )

    if parsed.intent == "general_question":
        return HealthcareMatchResponse(
            explanation=(
                parsed.general_reply
                or (
                    "I can help locate Ontario physiotherapists, "
                    "dietitians, and psychotherapists using private "
                    "or OHIP funding."
                )
            ),
            options=[],
        )

    # Defensive fallback. Normally the parser will classify the message
    # into one of the paths above.
    return HealthcareMatchResponse(
        explanation="What healthcare service are you looking for?",
        options=[],
    )


# ===========================
# Server-Compatible Agent Facade
# ===========================

class HealthcareAgentRunResult(BaseModel):
    """
    Minimal compatibility object matching the part of Pydantic AI's
    run result used by the existing server:

        result.output.explanation
        result.output.options
    """

    output: HealthcareMatchResponse


class HealthcareAgentFacade:
    """
    Keeps the existing server API unchanged.

    The server can continue to use:

        from physioAgent import agent
        result = agent.run_sync(payload.message)

    Internally, this wrapper:
    1. calls the parser agent to interpret the user's statement;
    2. preserves clarification state across turns;
    3. executes the provider search directly in Python only when ready;
    4. returns HealthcareMatchResponse as result.output.
    """

    def __init__(self) -> None:
        self._state = ConversationState()
        self._lock = threading.Lock()

    def run_sync(
        self,
        user_prompt: str,
        *args,
        **kwargs,
    ) -> HealthcareAgentRunResult:
        """
        Accept extra positional and keyword arguments for compatibility
        with code that previously called Pydantic AI's Agent.run_sync().
        """

        if not isinstance(user_prompt, str):
            raise TypeError("user_prompt must be a string")

        cleaned_prompt = user_prompt.strip()

        if not cleaned_prompt:
            return HealthcareAgentRunResult(
                output=HealthcareMatchResponse(
                    explanation="Please enter a healthcare request.",
                    options=[],
                )
            )

        # The existing FastAPI endpoint is synchronous and may run in
        # different worker threads. Protect the shared conversation state.
        with self._lock:
            response = run_healthcare_assistant(
                user_prompt=cleaned_prompt,
                state=self._state,
            )

        return HealthcareAgentRunResult(
            output=response,
        )

    def reset(self) -> None:
        """
        Optional helper for tests or a future reset endpoint.
        The existing server does not need to call this.
        """

        with self._lock:
            self._state = ConversationState()


# This is the name imported by the unchanged server.py.
agent = HealthcareAgentFacade()


# ===========================
# Interactive Test
# ===========================

if __name__ == "__main__":
    print("Ontario healthcare matching assistant")
    print("Type 'quit' to exit.\n")

    while True:
        user_prompt = input("User: ").strip()

        if user_prompt.lower() in {"quit", "exit"}:
            break

        result = agent.run_sync(user_prompt)
        response = result.output

        print("\nAssistant:")
        print(response.explanation)

        for option in response.options:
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

        print()