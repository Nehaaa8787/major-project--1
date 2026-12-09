"""
CottonSense agricultural knowledge retriever - disease- and section-aware.

Reads locally processed agricultural PDF chunks and returns disease-specific
evidence ranked by the farmer's question and the type of information requested.

No paid API, embeddings, or changes to the prediction pipeline are required.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "agricultural_knowledge" / "processed" / "agricultural_chunks.jsonl"

DISEASE_ALIASES = {
    "alternaria leaf spot": ["alternaria leaf spot", "alternaria leaf blight", "alternaria"],
    "powdery mildew": ["powdery mildew"],
    "verticillium wilt": ["verticillium wilt", "verticillium"],
    "bacterial blight": ["bacterial blight", "bacterial leaf blight", "blackarm",
                         "black arm", "angular leaf spot"],
    "cotton leaf curl virus": ["cotton leaf curl virus", "cotton leaf curl disease",
                               "clcud", "curl virus"],
    "fusarium wilt": ["fusarium wilt", "fusarium", "fussarium wilt"],
    "healthy": ["healthy", "general cotton crop management", "cotton crop management"],
}

LOCATION_ALIASES = {
    "india": ["india", "bharat"], "tamil nadu": ["tamil nadu", "tamilnadu"],
    "karnataka": ["karnataka"], "gujarat": ["gujarat"],
    "maharashtra": ["maharashtra"], "telangana": ["telangana"],
    "andhra pradesh": ["andhra pradesh"], "punjab": ["punjab"],
    "haryana": ["haryana"], "rajasthan": ["rajasthan"],
    "madhya pradesh": ["madhya pradesh"], "uttar pradesh": ["uttar pradesh"],
}

AUTHORITY_WEIGHT = {
    "national_research_institute": 5,
    "government_technical_package": 4,
    "state_agricultural_university": 3,
    "official_extension_source": 3,
    "international_research_organization": 3,
}

# Categories are inferred from chunk text; they are not claims that the source
# explicitly uses these exact headings.
SECTION_PATTERNS = {
    "management": [
        r"\bmanagement\b", r"\bcontrol\b", r"\bmanage(?:ment)? practices\b",
        r"\bmanagement practices\b", r"\bcontrol measures\b",
        r"\bplant protection\b", r"\b fungicid(?:e|es|al)\b",
        r"\bbio.?control\b", r"\bcultural practices\b",
        r"\bseed treatment\b", r"\bspray(?:ing)?\b",
    ],
    "symptoms": [
        r"\bsymptom(?:s)?\b", r"\blesion(?:s)?\b", r"\bspots?\b",
        r"\bdefoliation\b", r"\byellow(?:ing)?\b", r"\bwilting\b",
        r"\bnecrosis\b", r"\bchlorosis\b",
    ],
    "causal_agent": [
        r"\bcaused by\b", r"\bincited by\b", r"\bpathogen\b",
        r"\bfungus\b", r"\bbacterium\b", r"\bvirus\b",
        r"\bscientific name\b",
    ],
    "disease_development": [
        r"\bfavourable conditions\b", r"\bfavorable conditions\b",
        r"\bweather\b", r"\bhumidity\b", r"\btemperature\b",
        r"\bspread\b", r"\binfection\b", r"\bconidia\b", r"\bspores?\b",
    ],
    "regional_occurrence": [
        r"\bkarnataka\b", r"\bdharwad\b", r"\bmaharashtra\b",
        r"\bgujarat\b", r"\bandhra pradesh\b", r"\btamil nadu\b",
        r"\bprevalent\b", r"\boccurr(?:ence|ing)\b", r"\bregion(?:al)?\b",
    ],
    "crop_loss": [
        r"\byield loss(?:es)?\b", r"\bcrop loss(?:es)?\b",
        r"\bloss(?:es)? up to\b", r"\bpercent(?:age)? loss\b",
    ],
    "monitoring": [
        r"\bmonitor(?:ing)?\b", r"\bincidence\b", r"\bseverity\b",
        r"\bgrade [0-9]\b", r"\bsampling\b", r"\bscoring\b",
    ],
}

SECTION_INTENT_TERMS = {
    "management": ["manage", "management", "control", "treatment", "prevent",
                   "prevention", "remedy", "spray", "medicine", "solution"],
    "symptoms": ["symptom", "identify", "identification", "appearance", "look",
                 "sign", "visible"],
    "causal_agent": ["cause", "causal", "pathogen", "organism"],
    "disease_development": ["spread", "weather", "condition", "favourable",
                            "favorable", "infection", "development"],
    "regional_occurrence": ["location", "region", "regional", "karnataka",
                            "dharwad", "district", "area", "prevalence"],
    "crop_loss": ["loss", "yield", "damage", "impact"],
    "monitoring": ["monitor", "incidence", "severity", "survey", "assess"],
}

TOC_MARKERS = [
    "table of contents", "contents", "chapter ", "........", ".........",
]
TOC_PENALTY = 18


def _normalise(value: Any) -> str:
    text = str(value or "").casefold().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in _normalise(text).split() if len(t) > 2}


def _contains_term(text: str, term: str) -> bool:
    text, term = _normalise(text), _normalise(term)
    return bool(term) and re.search(
        r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text
    ) is not None


def _resolve_disease(prediction: str) -> tuple[str, list[str]]:
    value = _normalise(prediction)
    for canonical, aliases in DISEASE_ALIASES.items():
        if value == canonical or value in aliases:
            return canonical, aliases
    for canonical, aliases in DISEASE_ALIASES.items():
        if any(_contains_term(value, alias) for alias in aliases):
            return canonical, aliases
    return value, [value] if value else []


def _location_context(address: str) -> dict[str, str | None]:
    text = _normalise(address)
    country = state = None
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
    scopes = [_normalise(x) for x in (source_geography or [])]
    country = _normalise(location.get("country"))
    state = _normalise(location.get("state"))
    if not scopes:
        return True, "geographic scope not specified by source"
    if "india" in scopes:
        if country == "india":
            return True, "India-wide source"
        if not country:
            return True, "India-wide source; farmer country not confirmed"
    state_scopes = {x for x in scopes if x not in {"india", "global", "international"}}
    if state_scopes:
        if state and state in state_scopes:
            return True, "state-specific source matches confirmed state"
        return False, "state-specific source does not match / location not confirmed"
    if any(x in {"global", "international"} for x in scopes):
        return True, "international source"
    return False, "source geography does not match confirmed location"


def _classify_sections(text: str) -> list[str]:
    value = _normalise(text)
    return [
        section for section, patterns in SECTION_PATTERNS.items()
        if any(re.search(pattern, value) for pattern in patterns)
    ]


def _requested_sections(question: str) -> list[str]:
    q = _normalise(question)
    requested = []
    for section, terms in SECTION_INTENT_TERMS.items():
        if any(_contains_term(q, term) for term in terms):
            requested.append(section)
    return requested


def _is_toc(text: str) -> bool:
    value = _normalise(text)
    # TOC-like chunks have multiple chapter labels or dotted leader/page-number patterns.
    chapter_count = len(re.findall(r"\bchapter\s+\d+\b", value))
    dotted_leaders = len(re.findall(r"\.{3,}", text))
    return (
        any(marker in value for marker in TOC_MARKERS[:2])
        or chapter_count >= 2
        or dotted_leaders >= 2
    )


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge chunks not found: {path}\nRun the PDF ingestion scripts first."
        )
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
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
    requested_sections: list[str] | None = None,
) -> dict:
    disease, aliases = _resolve_disease(prediction)
    location = _location_context(address)
    chunks = load_chunks(chunks_path)
    if not disease:
        return {"disease": None, "location_context": location, "evidence": [],
                "source_count": 0, "retrieval_note": "No disease prediction was supplied."}

    wanted_sections = requested_sections or _requested_sections(question)
    ranked = []
    for chunk in chunks:
        raw_text = chunk.get("text", "")
        raw_title = chunk.get("source_title", "")
        text = _normalise(raw_text)
        title = _normalise(raw_title)

        matched = [a for a in aliases if len(a) >= 6 and (
            _contains_term(text, a) or _contains_term(title, a)
        )]
        if not matched:
            continue

        eligible, applicability = _geography_match(chunk.get("geography", []), location)
        if not eligible:
            continue

        sections = _classify_sections(raw_text)
        toc = _is_toc(raw_text)
        full_match = _contains_term(text, disease) or _contains_term(title, disease)
        occurrences = sum(len(re.findall(
            r"(?<![a-z0-9])" + re.escape(_normalise(a)) + r"(?![a-z0-9])", text
        )) for a in matched)
        score = (12 if full_match else 6)
        score += min(occurrences, 8) * 2
        score += min(len(_tokens(question) & _tokens(raw_text)), 8)
        score += AUTHORITY_WEIGHT.get(chunk.get("authority"), 1)
        if disease in [_normalise(x) for x in chunk.get("disease_tags", [])]:
            score += 1
        if wanted_sections:
            score += 8 * len(set(sections) & set(wanted_sections))
            if not set(sections) & set(wanted_sections):
                score -= 4
        if toc:
            score -= TOC_PENALTY

        ranked.append({
            "score": score, "chunk": chunk, "applicability": applicability,
            "matched_terms": matched, "sections": sections, "is_toc": toc,
        })

    ranked.sort(key=lambda x: (x["score"], x["chunk"].get("year") or 0), reverse=True)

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
            "sections": item["sections"],
            "requested_sections": wanted_sections,
            "is_table_of_contents_like": item["is_toc"],
            "disease_tags": chunk.get("disease_tags", []),
            "geography": chunk.get("geography", []),
            "geographic_applicability": item["applicability"],
            "relevance_score": item["score"],
        })

    note = (
        "Evidence is ranked by disease mention, question relevance, inferred content "
        "section and source authority. Section labels are inferred from text, not "
        "verified document headings. Retrieved evidence is not proof of a field "
        "diagnosis. Verify source date, crop stage, regional applicability and current "
        "local advisories before any chemical-control recommendation."
        if evidence else
        "No disease-specific matching evidence was found in the processed documents "
        "for this location. Do not invent a recommendation; consult an agricultural "
        "extension expert or add approved sources."
    )
    return {
        "disease": disease,
        "location_context": location,
        "requested_sections": wanted_sections,
        "evidence": evidence,
        "source_count": len(seen_sources),
        "retrieval_note": note,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search the CottonSense agricultural knowledge base.")
    parser.add_argument("--disease", required=True, help="Model disease label")
    parser.add_argument("--location", default="", help="Farmer-confirmed location")
    parser.add_argument("--question", default="", help="Farmer's question")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--sections", nargs="*", choices=list(SECTION_PATTERNS),
                        help="Optional explicit section filter/priority")
    args = parser.parse_args()
    result = retrieve_knowledge(
        prediction=args.disease, address=args.location, question=args.question,
        top_k=args.top_k, requested_sections=args.sections,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
