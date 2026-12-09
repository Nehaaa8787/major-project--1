"""
CottonSense agricultural knowledge retriever.

First version:
- Reads agricultural_knowledge/processed/agricultural_chunks.jsonl
- Filters by disease metadata and geographic applicability
- Ranks matching chunks with lightweight keyword scoring
- Returns evidence snippets with traceable source/page metadata

No paid API, embeddings, or changes to the prediction pipeline are required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = (
    BASE_DIR
    / "agricultural_knowledge"
    / "processed"
    / "agricultural_chunks.jsonl"
)

# Map the exact model output labels and common spelling variants to
# the disease labels used in the source registry.
DISEASE_ALIASES = {
    "alternaria leaf spot": [
        "alternaria leaf spot",
        "alternaria leaf blight",
        "alternaria",
    ],
    "powdery mildew": [
        "powdery mildew",
    ],
    "verticillium wilt": [
        "verticillium wilt",
        "verticillium",
    ],
    "bacterial blight": [
        "bacterial blight",
        "bacterial leaf blight",
        "bacterial blight of cotton",
    ],
    "cotton leaf curl virus": [
        "cotton leaf curl virus",
        "cotton leaf curl disease",
        "clcud",
        "curl virus",
    ],
    "fusarium wilt": [
        "fusarium wilt",
        "fusarium",
        "fussarium wilt",
    ],
    "healthy": [
        "healthy",
        "general cotton crop management",
        "cotton crop management",
    ],
}

# These are general country/state labels, not district-specific rules.
# The source registry remains the authority for each source's declared scope.
LOCATION_ALIASES = {
    "india": ["india", "bharat"],
    "tamil nadu": ["tamil nadu", "tamilnadu"],
    "karnataka": ["karnataka"],
    "gujarat": ["gujarat"],
    "maharashtra": ["maharashtra"],
    "telangana": ["telangana"],
    "andhra pradesh": ["andhra pradesh"],
    "punjab": ["punjab"],
    "haryana": ["haryana"],
    "rajasthan": ["rajasthan"],
    "madhya pradesh": ["madhya pradesh"],
    "uttar pradesh": ["uttar pradesh"],
}

AUTHORITY_WEIGHT = {
    "national_research_institute": 5,
    "government_technical_package": 4,
    "state_agricultural_university": 3,
    "official_extension_source": 3,
    "international_research_organization": 3,
}


def _normalise(value: Any) -> str:
    text = str(value or "").casefold().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    return {
        token for token in _normalise(text).split()
        if len(token) > 2
    }


def _resolve_disease(prediction: str) -> tuple[str, list[str]]:
    normalised = _normalise(prediction)

    for canonical, aliases in DISEASE_ALIASES.items():
        if normalised == canonical or normalised in aliases:
            return canonical, aliases

    # Conservative partial matching for model labels such as "bacterial_blight".
    for canonical, aliases in DISEASE_ALIASES.items():
        if any(alias in normalised for alias in aliases if len(alias) > 5):
            return canonical, aliases

    return normalised, [normalised] if normalised else []


def _location_context(address: str) -> dict[str, str | None]:
    """
    Best-effort extraction from the farmer's manually confirmed address.
    This does not geocode, infer a farm boundary, or identify a district.
    """
    text = _normalise(address)
    country = None
    state = None

    for label, aliases in LOCATION_ALIASES.items():
        if any(alias in text for alias in aliases):
            if label == "india":
                country = "India"
            else:
                state = label.title()

    # A recognised Indian state in the address implies India only when
    # the address itself does not identify another country.
    if state and country is None:
        country = "India"

    return {"country": country, "state": state}


def _geography_match(source_geography: list[str], location: dict) -> tuple[bool, str]:
    """
    Returns (eligible, applicability_label).

    Nationwide sources can be used when India is identified.
    State-specific sources are eligible only when the state matches.
    If the farmer's location is unknown, national sources remain eligible,
    but state-specific sources are not treated as locally applicable.
    """
    scopes = [_normalise(item) for item in (source_geography or [])]
    country = _normalise(location.get("country"))
    state = _normalise(location.get("state"))

    if not scopes:
        return True, "geographic scope not specified by source"

    if "india" in scopes:
        if country == "india":
            return True, "India-wide source"
        if not country:
            return True, "India-wide source; farmer country not confirmed"

    state_scopes = {
        scope for scope in scopes
        if scope not in {"india", "global", "international"}
    }

    if state_scopes:
        if state and state in state_scopes:
            return True, "state-specific source matches confirmed state"
        return False, "state-specific source does not match / location not confirmed"

    if any(scope in {"global", "international"} for scope in scopes):
        return True, "international source"

    return False, "source geography does not match confirmed location"


def _purpose_score(text: str, question: str) -> int:
    q = _tokens(question)
    t = _tokens(text)
    return min(len(q & t), 12)


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge chunks not found: {path}\n"
            "Run ingest_agricultural_pdfs.py first."
        )

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if isinstance(record, dict) and record.get("text"):
                    records.append(record)
            except json.JSONDecodeError:
                print(f"[WARNING] Skipping invalid JSON on line {line_number}")

    return records


def retrieve_knowledge(
    prediction: str,
    address: str = "",
    question: str = "",
    top_k: int = 6,
    chunks_path: Path = CHUNKS_PATH,
) -> dict:
    """
    Retrieve disease-relevant evidence.

    Returns a dictionary with:
      disease, location_context, evidence, source_count, retrieval_note
    """
    canonical_disease, aliases = _resolve_disease(prediction)
    location = _location_context(address)
    chunks = load_chunks(chunks_path)

    if not canonical_disease:
        return {
            "disease": None,
            "location_context": location,
            "evidence": [],
            "source_count": 0,
            "retrieval_note": "No disease prediction was supplied.",
        }

    ranked = []

    for chunk in chunks:
        tags = [_normalise(tag) for tag in chunk.get("disease_tags", [])]
        text = _normalise(chunk.get("text", ""))
        title = _normalise(chunk.get("source_title", ""))

        # Strictly prefer explicit disease tags. If metadata has no tags,
        # only accept a text match to a disease alias.
        tag_match = any(
            tag == canonical_disease or tag in aliases
            for tag in tags
        )
        text_match = any(
            alias in text or alias in title
            for alias in aliases
            if len(alias) >= 6
        )

        if not tag_match and not text_match:
            continue

        eligible, applicability = _geography_match(
            chunk.get("geography", []),
            location,
        )
        if not eligible:
            continue

        score = 0
        score += 12 if tag_match else 5
        score += max(
            (text.count(alias) for alias in aliases if len(alias) >= 6),
            default=0,
        )
        score += _purpose_score(chunk.get("text", ""), question)
        score += AUTHORITY_WEIGHT.get(chunk.get("authority"), 1)

        use_for = " ".join(chunk.get("use_for", []))
        question_terms = _tokens(question)
        if "prevention" in use_for and any(
            term in question_terms for term in {"prevent", "prevention", "avoid"}
        ):
            score += 2
        if "disease_management" in use_for or "integrated_management" in use_for:
            score += 1

        ranked.append({
            "score": score,
            "chunk": chunk,
            "applicability": applicability,
        })

    ranked.sort(
        key=lambda item: (
            item["score"],
            item["chunk"].get("year") or 0,
        ),
        reverse=True,
    )

    evidence = []
    seen_sources = set()

    for item in ranked[:max(1, top_k)]:
        chunk = item["chunk"]
        source_id = chunk.get("source_id", "unknown")
        seen_sources.add(source_id)

        evidence.append({
            "text": chunk.get("text", ""),
            "source_title": chunk.get("source_title", "Unknown source"),
            "organization": chunk.get("organization", "Unknown organization"),
            "year": chunk.get("year"),
            "url": chunk.get("url"),
            "page": chunk.get("page"),
            "source_id": source_id,
            "disease_tags": chunk.get("disease_tags", []),
            "geography": chunk.get("geography", []),
            "geographic_applicability": item["applicability"],
            "relevance_score": item["score"],
        })

    note = (
        "Retrieved evidence is drawn from the locally processed source documents. "
        "A matching disease tag or text match is not proof of a field diagnosis. "
        "Check source date, regional applicability, crop stage, and current local "
        "advisories before presenting any chemical-control recommendation."
    )

    if not evidence:
        note = (
            "No matching evidence was found in the currently processed documents. "
            "Do not invent a recommendation. Expand the approved source collection "
            "or ask the farmer to consult a local agricultural extension expert."
        )

    return {
        "disease": canonical_disease,
        "location_context": location,
        "evidence": evidence,
        "source_count": len(seen_sources),
        "retrieval_note": note,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Search the CottonSense agricultural knowledge base."
    )
    parser.add_argument("--disease", required=True, help="Model disease label")
    parser.add_argument("--location", default="", help="Farmer-confirmed location")
    parser.add_argument("--question", default="", help="Farmer's question")
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    result = retrieve_knowledge(
        prediction=args.disease,
        address=args.location,
        question=args.question,
        top_k=args.top_k,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
