# ==========================================================
# COTTONSENSE AI FARMING ASSISTANT
# GEMINI + WEATHER + LOCATION + AGRICULTURAL KNOWLEDGE BASE
# ==========================================================

import os
import json
import requests

from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

# Local, offline retriever. No paid embedding/API service is used.
from knowledge_retriever_section_aware import retrieve_knowledge


# ==========================================================
# ENVIRONMENT
# ==========================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# A section label alone is not enough to call a chunk a management
# recommendation. Require an actual action / practice in the text.
MANAGEMENT_ACTION_TERMS = (
    "remove", "rogue", "destroy", "collect", "incorporate",
    "burn", "bury", "eradicate", "avoid", "maintain", "rotate",
    "rotation", "resistant variety", "resistant varieties",
    "seed treatment", "seed dressing", "field sanitation",
    "crop residue", "plant debris", "fungicide", "spray",
    "application", "apply", "bio-control", "biocontrol",
    "biological control", "cultural control", "control measures",
    "management practices", "weed control", "deep ploughing",
)


# ==========================================================
# WEATHER SERVICE
# ==========================================================

def get_weather(latitude, longitude):
    """Fetch current weather and the next 24-hour forecast."""
    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "rain,wind_speed_10m,weather_code"
            ),
            "hourly": (
                "temperature_2m,relative_humidity_2m,"
                "precipitation_probability,precipitation,wind_speed_10m"
            ),
            "forecast_days": 2,
            "timezone": "auto",
        },
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    hourly = data.get("hourly", {})
    next_24_hours = {
        key: values[:24]
        for key, values in hourly.items()
        if isinstance(values, list)
    }
    return {
        "current": data.get("current", {}),
        "next_24_hours": next_24_hours,
        "timezone": data.get("timezone", "Local time"),
        "source": "Open-Meteo",
    }


# ==========================================================
# KNOWLEDGE-BASE EVIDENCE FILTERING
# ==========================================================

def _is_actionable_management_evidence(item):
    """
    Conservative filter: the retriever's inferred 'management' label can
    be triggered by generic words or a table of contents. Keep only chunks
    that contain an identifiable agricultural action/practice.
    """
    if item.get("is_table_of_contents_like"):
        return False

    if "management" not in item.get("sections", []):
        return False

    text = str(item.get("text", "")).casefold()
    return any(term in text for term in MANAGEMENT_ACTION_TERMS)


def _compact_evidence(item):
    """Keep the prompt compact while preserving traceable source metadata."""
    return {
        "text": str(item.get("text", ""))[:3500],
        "source_title": item.get("source_title"),
        "organization": item.get("organization"),
        "year": item.get("year"),
        "page": item.get("page"),
        "url": item.get("url"),
        "sections": item.get("sections", []),
        "geographic_applicability": item.get("geographic_applicability"),
        "is_table_of_contents_like": item.get("is_table_of_contents_like", False),
    }


def _question_requests_management(question):
    terms = (
        "manage", "management", "control", "treat", "treatment",
        "prevent", "prevention", "remedy", "spray", "medicine",
        "solution", "what should i do", "how can i stop",
    )
    value = (question or "").casefold()
    return any(term in value for term in terms)


# ==========================================================
# BUILD FARM CONTEXT
# ==========================================================

def build_context(prediction, address, latitude, longitude, question=""):
    context = {
        "detected_disease": prediction or "No prediction available",
        "confirmed_location": address or "Location not selected",
    }

    # Retrieve relevant chunks from the locally processed official documents.
    if prediction:
        try:
            retrieved = retrieve_knowledge(
                prediction=prediction,
                address=address or "",
                question=question or "",
                top_k=10,
            )

            all_evidence = retrieved.get("evidence", [])
            management_evidence = [
                item for item in all_evidence
                if _is_actionable_management_evidence(item)
            ]

            # Keep TOC-like content out of the evidence supplied to Gemini.
            clean_evidence = [
                item for item in all_evidence
                if not item.get("is_table_of_contents_like", False)
            ]

            context["agricultural_knowledge"] = {
                "disease": retrieved.get("disease"),
                "location_context": retrieved.get("location_context"),
                "requested_sections": retrieved.get("requested_sections", []),
                "evidence": [_compact_evidence(x) for x in clean_evidence[:7]],
                "management_evidence": [
                    _compact_evidence(x) for x in management_evidence[:5]
                ],
                "management_evidence_available": bool(management_evidence),
                "source_count": retrieved.get("source_count", 0),
                "retrieval_note": retrieved.get("retrieval_note"),
            }

        except Exception as error:
            context["agricultural_knowledge_error"] = (
                "The local agricultural knowledge base could not be searched: "
                + str(error)
            )

    # Weather is independent of the agricultural document retrieval.
    if latitude is not None and longitude is not None:
        try:
            context["weather"] = get_weather(float(latitude), float(longitude))
        except Exception as error:
            context["weather_note"] = (
                "Weather service is temporarily unavailable. Do not invent "
                "current weather conditions. " + str(error)
            )
    else:
        context["weather_note"] = (
            "The farmer has not confirmed a location. Do not claim to know "
            "the local weather. Ask the farmer to select a location for "
            "weather-specific recommendations."
        )

    return context


# ==========================================================
# GEMINI RESPONSE GENERATION
# ==========================================================

def ask_gemini(message, history, context):
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your .env file."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    system_instruction = """
You are CottonSense AI, an agricultural information assistant focused
on cotton cultivation in India.

EVIDENCE AND SAFETY RULES (MUST FOLLOW):
1. GateProtoNet's disease label is an AI prediction, not a confirmed
   field diagnosis. Use wording such as "the model predicts".
2. The agricultural_knowledge.evidence entries are retrieved excerpts
   from the listed documents. Use them only for claims they actually
   support. Do not invent facts, practices, sources, page numbers or URLs.
3. The inferred section labels are retrieval hints, not proof that a
   passage is a formal management recommendation.
4. For management/treatment questions, use ONLY
   agricultural_knowledge.management_evidence as support for
   disease-specific management actions. Do not turn symptom descriptions,
   disease lists, monitoring tables or a table of contents into treatment
   advice.
5. If management_evidence_available is false, explicitly say that the
   available retrieved documents do not provide enough verified,
   disease-specific management guidance for this question. You may give
   safe non-chemical general precautions only when they are directly
   supported by the supplied evidence. Do not fill the gap from memory.
   Suggest confirmation from the local KVK or agricultural university.
6. Never invent pesticide/product names, active ingredients, dosages,
   concentrations, mixtures, spray intervals or chemical schedules.
   Do not recommend chemical application unless the supplied evidence
   explicitly supports it and it is clearly current and locally applicable.
   Even then, advise checking the current product label and local official
   advisory before use.
7. Distinguish India-wide information from state/district-specific
   information. Do not claim that an India-wide source is a Dharwad-specific
   recommendation.
8. Weather values may be stated only if present in the supplied weather
   object. Do not infer disease risk from weather unless the relationship
   is supported by the supplied evidence.
9. Do not invent local schemes, KVK contacts, market availability or
   government services.
10. If evidence is missing or conflicting, state the limitation clearly.

RESPONSE STYLE:
- Use simple, clear English suitable for farmers.
- Be practical, concise and respectful.
- Prefer numbered steps for actions.
- Explain uncertainty without alarming the farmer.
- For relevant questions, use headings such as Immediate observations,
  What the sources support, Precautions, Weather/location context, and
  When to consult an expert. Do not force every heading into every answer.
- If useful information is missing, ask one focused follow-up question.
""".strip()

    contents = []
    for item in (history or [])[-8:]:
        role = "user" if item.get("role") == "user" else "model"
        text = str(item.get("text", ""))[:2000]
        if text:
            contents.append({
                "role": role,
                "parts": [{"text": text}],
            })

    current_prompt = (
        "FARM CONTEXT (JSON):\n"
        + json.dumps(context, ensure_ascii=False, indent=2, default=str)
        + "\n\nFARMER QUESTION:\n"
        + str(message)
        + "\n\nAnswer using the evidence and safety rules. "
          "Do not expose internal implementation details."
    )
    contents.append({
        "role": "user",
        "parts": [{"text": current_prompt}],
    })

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config={
            "system_instruction": system_instruction,
            "temperature": 0.25,
            "max_output_tokens": 1200,
        },
    )

    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    # Add a deterministic source list so the farmer can trace retrieved
    # claims without relying on the model to reproduce URLs accurately.
    knowledge = context.get("agricultural_knowledge", {})
    cited_items = (
        knowledge.get("management_evidence", [])
        if _question_requests_management(message)
        else knowledge.get("evidence", [])
    )

    source_lines = []
    seen = set()
    for item in cited_items:
        key = (item.get("source_title"), item.get("page"), item.get("url"))
        if key in seen:
            continue
        seen.add(key)
        title = item.get("source_title") or "Agricultural source"
        organization = item.get("organization") or "Organization not specified"
        page = item.get("page")
        url = item.get("url")
        line = f"- {title} — {organization}"
        if page is not None:
            line += f", PDF page {page}"
        if url:
            line += f"\n  {url}"
        source_lines.append(line)

    if source_lines:
        answer += "\n\nSources retrieved:\n" + "\n".join(source_lines)
    elif _question_requests_management(message):
        answer += (
            "\n\nSource note: No sufficiently actionable, disease-specific "
            "management passage was retrieved from the current local "
            "knowledge base for this question."
        )

    return answer
