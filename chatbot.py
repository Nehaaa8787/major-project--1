# ==========================================================
# COTTONSENSE AI FARMING ASSISTANT
# GEMINI + WEATHER + REGIONAL RECOMMENDATIONS
# ==========================================================

import os
import requests

from google import genai
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

from recommendations import get_recommendations


# ==========================================================
# ENVIRONMENT
# ==========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


# ==========================================================
# WEATHER SERVICE
# ==========================================================

def get_weather(latitude, longitude):

    """
    Fetch current weather and the next 24-hour forecast
    for the farmer's confirmed coordinates.
    """

    response = requests.get(

        WEATHER_URL,

        params={

            "latitude": latitude,

            "longitude": longitude,

            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation,"
                "rain,"
                "wind_speed_10m,"
                "weather_code"
            ),

            "hourly": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation_probability,"
                "precipitation,"
                "wind_speed_10m"
            ),

            "forecast_days": 2,

            "timezone": "auto"

        },

        timeout=15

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

        "source": "Open-Meteo"

    }


# ==========================================================
# BUILD FARM CONTEXT
# ==========================================================

def build_context(
    prediction,
    address,
    latitude,
    longitude
):

    context = {

        "detected_disease": (
            prediction or "No prediction available"
        ),

        "confirmed_location": (
            address or "Location not selected"
        )

    }


    # ------------------------------------------------------
    # DISEASE RECOMMENDATIONS
    # ------------------------------------------------------

    if prediction:

        try:

            recommendations = get_recommendations(

                prediction,

                address or ""

            )

            context["disease_recommendations"] = (
                recommendations
            )

        except Exception as error:

            context["recommendation_note"] = (
                "Disease recommendation data unavailable: "
                + str(error)
            )


    # ------------------------------------------------------
    # WEATHER
    # ------------------------------------------------------

    if latitude is not None and longitude is not None:

        try:

            context["weather"] = get_weather(

                float(latitude),

                float(longitude)

            )

        except Exception as error:

            context["weather_note"] = (
                "Weather service is temporarily unavailable. "
                "Do not invent current weather conditions. "
                + str(error)
            )

    else:

        context["weather_note"] = (
            "The farmer has not confirmed a location. "
            "Do not claim to know the local weather. "
            "Ask the farmer to select a location for "
            "weather-specific recommendations."
        )

    return context


# ==========================================================
# GEMINI RESPONSE GENERATION
# ==========================================================

def ask_gemini(message, history, context):

    if not GEMINI_API_KEY:

        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Add it to your .env file."
        )


    client = genai.Client(

        api_key=GEMINI_API_KEY

    )


    # ------------------------------------------------------
    # SYSTEM INSTRUCTIONS
    # ------------------------------------------------------

    system_instruction = """

You are CottonSense AI, an intelligent agricultural assistant
specialized in cotton cultivation in India.

Your purpose is to provide useful, understandable and practical
guidance to cotton farmers.

IMPORTANT CONTEXT:

You receive:
1. Disease prediction from GateProtoNet.
2. Confirmed farmer location.
3. Disease-specific recommendation knowledge.
4. Current weather and weather forecast from Open-Meteo.
5. Previous conversation messages.

Use all available information when answering.

DISEASE GUIDANCE:

- Treat the GateProtoNet output as an AI prediction, not a
  guaranteed field diagnosis.
- Explain the predicted disease in simple language.
- Use the supplied recommendation knowledge.
- Give practical immediate management steps.
- Explain preventive measures.
- Do not promise that severely affected plants can recover.

LOCATION-BASED GUIDANCE:

- Use the confirmed district and state when available.
- Adapt recommendations to the supplied regional information.
- Use the regional recommendations supplied in the context.
- Never invent district-specific agricultural practices,
  government schemes, KVK phone numbers or local availability.
- If verified local information is unavailable, clearly say so.
- Suggest contacting the nearest Krishi Vigyan Kendra or
  state agricultural extension officer.

WEATHER:

- Use only the weather data supplied in the context.
- Explain current temperature, humidity and rainfall where useful.
- Explain relevant upcoming forecast conditions.
- Relate weather to disease risk and field management only
  where scientifically appropriate.
- Never invent weather values.
- If the weather service is unavailable, clearly say so.

CHEMICAL SAFETY:

- Never invent pesticide names, quantities, concentrations,
  spray intervals or tank mixtures.
- Do not recommend unnecessary blanket spraying.
- Recommend following current locally approved agricultural
  advisories and product labels.
- Mention appropriate protective equipment when chemical
  applications are discussed.

ANSWER STYLE:

- Use simple English.
- Be practical and specific.
- Prefer numbered steps.
- Avoid generic repetitive answers.
- Explain why a recommendation is useful.
- Use the farmer's location and weather context when relevant.
- If information is missing, ask one focused follow-up question.

For relevant questions, organize responses under:

1. Immediate Actions
2. Disease Management
3. Preventive Measures
4. Weather and Regional Advice
5. When to Consult an Agricultural Expert

Do not force every heading into short answers.

Focus on cotton cultivation and cotton crop management.

""".strip()


    # ------------------------------------------------------
    # CONVERSATION HISTORY
    # ------------------------------------------------------

    contents = []

    for item in (history or [])[-8:]:

        role = (

            "user"

            if item.get("role") == "user"

            else "model"

        )

        text = str(item.get("text", ""))[:2000]

        if text:

            contents.append({

                "role": role,

                "parts": [

                    {"text": text}

                ]

            })


    # ------------------------------------------------------
    # CURRENT FARM CONTEXT
    # ------------------------------------------------------

    current_prompt = f"""

FARM CONTEXT:

{context}

FARMER QUESTION:

{message}

Use the farm context to provide relevant recommendations.

""".strip()


    contents.append({

        "role": "user",

        "parts": [

            {"text": current_prompt}

        ]

    })


    # ------------------------------------------------------
    # GEMINI API CALL
    # ------------------------------------------------------

    response = client.models.generate_content(

        model=GEMINI_MODEL,

        contents=contents,

        config={

            "system_instruction": system_instruction,

            "temperature": 0.35,

            "max_output_tokens": 1000

        }

    )


    answer = (response.text or "").strip()

    if not answer:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return answer