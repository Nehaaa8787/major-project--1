"""
CottonSense agricultural knowledge retriever - disease-specific filtering.

Reads locally processed agricultural PDF chunks and returns only chunks whose
TEXT actually mentions the requested disease. Document-level disease tags are
used as metadata, not as proof that every chunk discusses that disease.

No paid API, embeddings, or changes to the prediction pipeline are required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = (
    BASE_DIR / "agricultural_knowledge" / "processed" / "agricultural_chunks.jsonl"
)

DISEASE_ALIASES = {
    "alternaria leaf spot": [
        "alternaria leaf spot", "alternaria leaf blight", "alternaria"
    ],
    "powdery mildew": ["powdery mildew"],
    "verticillium wilt": ["verticillium wilt", "verticillium"],
    "bacterial blight": [
        "bacterial blight", "bacterial leaf blight", "blackarm",
        "black arm", "angular leaf spot"
    ],
    "cotton leaf curl virus": [
        "cotton leaf curl virus", "cotton leaf curl disease", "clcud",
        "curl virus"
    ],
    "fusarium wilt": ["fusarium wilt", "fusarium", "fussarium wilt"],
    "healthy": ["healthy", "general cotton crop management", "cotton crop management"],
}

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
    return {token for token in _normalise(text).split() if len(token) > 2}


def _contains_term(text: str, term: str) -> bool:
    """Match a complete phrase/word, avoiding accidental partial-word matches."""
    text = _normalise(text)
    term = _normalise(term)
    return bool(term) and re.search(
        r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text
    ) is not None


def _resolve_disease(prediction: str) -> tuple[str, list[str]]:
    normalised = _normalise(prediction)
    for canonical, aliases in DISEASE_ALIASES.items():
        if normalised == canonical or normalised in aliases:
            return canonical, aliases
    for canonical, aliases in DISEASE_ALIASES.items():
        if any(_contains_term(normalised, alias) for alias in aliases):
            return canonical, aliases
    return normalised, [normalised] if normalised else []


def _location_context(address: str) -> dict[str, str | None]:
    text = _normalise(address)
    country = None
    state = None
    for label, aliases in LOCATION_ALIASES.items():
        if any(_contains_term(text, alias) for alias in aliases):
            if label == "india":
                country = "India"
            else:
                state = label.title()
    if state and country is None:
        country = "India"
    return {"country": country, "state": state}


def _geography_match(source_geography: list[str], location: dict) -> tuple[bool, str]:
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
    return min(len(_tokens(question) & _tokens(text)), 8)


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
    canonical_disease, aliases = _resolve_disease(prediction)
    location = _location_context(address)
    chunks = load_chunks(chunks_path)

    if not canonical_disease:
        return {
            "disease": None, "location_context": location, "evidence": [],
            "source_count": 0, "retrieval_note": "No disease prediction was supplied."
        }

    ranked = []
    for chunk in chunks:
        raw_text = chunk.get("text", "")
        raw_title = chunk.get("source_title", "")
        text = _normalise(raw_text)
        title = _normalise(raw_title)

        # Critical safeguard: a chunk must itself mention the disease.
        # Document-level tags alone are not enough.
        matched_aliases = [
            alias for alias in aliases
            if len(alias) >= 6 and (
                _contains_term(text, alias) or _contains_term(title, alias)
            )
        ]
        if not matched_aliases:
            continue

        eligible, applicability = _geography_match(
            chunk.get("geography", []), location
        )
        if not eligible:
            continue

        # Explicit full disease-name mentions receive more weight than a
        # broad genus-name mention such as "Alternaria".
        full_name_match = _contains_term(text, canonical_disease) or _contains_term(
            title, canonical_disease
        )
        occurrence_count = sum(text.count(alias) for alias in matched_aliases)
        tags = [_normalise(tag) for tag in chunk.get("disease_tags", [])]
        tag_match = canonical_disease in tags

        score = 0
        score += 12 if full_name_match else 6
        score += min(occurrence_count, 8) * 2
        score += _purpose_score(raw_text, question)
        score += AUTHORITY_WEIGHT.get(chunk.get("authority"), 1)
        if tag_match:
            score += 1  # Small metadata bonus only; never sufficient by itself.

        ranked.append({
            "score": score,
            "chunk": chunk,
            "applicability": applicability,
            "matched_terms": matched_aliases,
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
            "matched_disease_terms": item["matched_terms"],
            "disease_tags": chunk.get("disease_tags", []),
            "geography": chunk.get("geography", []),
            "geographic_applicability": item["applicability"],
            "relevance_score": item["score"],
        })

    if evidence:
        note = (
            "Each returned chunk contains an explicit mention of the requested "
            "disease in its text or title. Document-level disease tags are only "
            "used as a small ranking bonus. Retrieved evidence is not proof of a "
            "field diagnosis. Verify source date, crop stage, regional applicability, "
            "and current local advisories before any chemical-control recommendation."
        )
    else:
        note = (
            "No disease-specific matching evidence was found in the currently "
            "processed documents for this location. Do not invent a recommendation. "
            "Add more approved sources or consult a local agricultural extension expert."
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
