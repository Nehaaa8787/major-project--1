"""
OCR-ingest a scanned cotton PDF into CottonSense's existing JSONL knowledge base.

Requirements inside the project's .venv:
    python -m pip install PyMuPDF pytesseract Pillow

Also install the Tesseract OCR application on Windows and ensure
tesseract.exe is on PATH. If needed, set TESSERACT_CMD below.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "agricultural_knowledge" / "documents" / "ICAR_CICR" / "TC_BL_17.pdf"
OUTPUT_PATH = BASE_DIR / "agricultural_knowledge" / "processed" / "agricultural_chunks.jsonl"

# If Windows cannot find Tesseract automatically, uncomment and adjust:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

SOURCE = {
    "source_id": "icar_cicr_handbook_cotton_plant_health_2013",
    "source_title": "Handbook of Cotton Plant Health",
    "organization": "ICAR - Central Institute for Cotton Research (CICR), Nagpur",
    "year": 2013,
    "url": "https://www.cicr.org.in/",
    "geography": ["India"],
    "authority": "national_research_institute",
    "use_for": ["disease_identification", "disease_management", "prevention", "cotton_plant_health"],
    "disease_tags": [
        "Alternaria Leaf Spot",
        "Fusarium Wilt",
        "Verticillium Wilt",
        "bacterial_blight",
        "curl_virus",
    ],
}

# Match only disease terms actually found in each OCR page/chunk.
DISEASE_TERMS = {
    "Alternaria Leaf Spot": [r"\balternaria\b"],
    "Fusarium Wilt": [r"\bfusarium\b"],
    "Verticillium Wilt": [r"\bverticillium\b"],
    "bacterial_blight": [r"\bbacterial leaf blight\b", r"\bangular leaf spot\b", r"\bblack arm\b"],
    "curl_virus": [r"\bcotton leaf curl\b", r"\bclcud\b"],
}

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_text(text: str, size: int = 1400, overlap: int = 200) -> list[str]:
    text = clean_text(text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + int(size * 0.55):
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def tags_for(text: str) -> list[str]:
    found = []
    for tag, patterns in DISEASE_TERMS.items():
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            found.append(tag)
    return found

def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}\n"
            "Place TC_BL_17.pdf in agricultural_knowledge/documents/ICAR_CICR/."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    # Avoid adding this handbook twice if the script is rerun.
                    if row.get("source_id") != SOURCE["source_id"]:
                        existing.append(row)
                except json.JSONDecodeError:
                    continue

    new_records = []
    with fitz.open(PDF_PATH) as pdf:
        total = len(pdf)
        for page_index, page in enumerate(pdf):
            # 2x render is a practical balance between OCR quality and speed.
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_text = clean_text(pytesseract.image_to_string(image, lang="eng"))

            if not page_text:
                continue

            for chunk_no, chunk in enumerate(split_text(page_text), start=1):
                # Keep page text even when no target disease term appears;
                # the retriever will only return it when disease terms match.
                record = {
                    "chunk_id": f"{SOURCE['source_id']}_p{page_index + 1}_c{chunk_no}",
                    "text": chunk,
                    "source_id": SOURCE["source_id"],
                    "source_title": SOURCE["source_title"],
                    "organization": SOURCE["organization"],
                    "year": SOURCE["year"],
                    "url": SOURCE["url"],
                    "page": page_index + 1,  # PDF page index, not printed page number
                    "geography": SOURCE["geography"],
                    "disease_tags": tags_for(chunk),
                    "authority": SOURCE["authority"],
                    "use_for": SOURCE["use_for"],
                }
                new_records.append(record)

            print(f"[OCR] Page {page_index + 1}/{total}: {len(page_text)} characters")

    all_records = existing + new_records
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nOCR ingestion complete.")
    print(f"New handbook chunks: {len(new_records)}")
    print(f"Existing other-source chunks retained: {len(existing)}")
    print(f"Total chunks in knowledge base: {len(all_records)}")
    print(f"Output: {OUTPUT_PATH}")
    print("\nNote: page values are PDF page numbers, not the printed page numbers shown inside the handbook.")

if __name__ == "__main__":
    main()
