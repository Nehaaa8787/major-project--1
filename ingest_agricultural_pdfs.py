from pathlib import Path
import json
import re
import pymupdf as fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "agricultural_knowledge"
REGISTRY_PATH = KNOWLEDGE_DIR / "source_registry.json"
OUTPUT_PATH = KNOWLEDGE_DIR / "processed" / "agricultural_chunks.jsonl"

def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_into_chunks(text, chunk_size=1100, overlap=180):
    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Prefer ending at a paragraph or sentence boundary.
        if end < len(text):
            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("; ", start, end)
            )
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks

def main():
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    records = []

    for source in registry["sources"]:
        if source.get("source_type") != "official_pdf":
            continue

        pdf_path = KNOWLEDGE_DIR / source["local_file"]
        if not pdf_path.exists():
            print(f"[SKIP] Missing PDF: {pdf_path}")
            continue

        print(f"[PROCESS] {source['title']}")
        try:
            with fitz.open(pdf_path) as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    page_text = clean_text(page.get_text("text"))
                    for chunk_number, chunk in enumerate(split_into_chunks(page_text), start=1):
                        records.append({
                            "chunk_id": f"{source['id']}_p{page_number}_c{chunk_number}",
                            "text": chunk,
                            "source_id": source["id"],
                            "source_title": source["title"],
                            "organization": source["organization"],
                            "year": source.get("year"),
                            "url": source["url"],
                            "page": page_number,
                            "geography": source.get("geography", []),
                            "disease_tags": source.get("disease_tags", []),
                            "authority": source.get("authority"),
                            "use_for": source.get("use_for", [])
                        })
        except Exception as exc:
            print(f"[ERROR] Could not process {pdf_path.name}: {exc}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nCompleted. Extracted {len(records)} text chunks.")
    print(f"Output: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
