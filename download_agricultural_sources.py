from pathlib import Path
import json
import requests

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "agricultural_knowledge"
REGISTRY = KNOWLEDGE_DIR / "source_registry.json"

def main():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for source in registry["sources"]:
        if source.get("source_type") != "official_pdf" or not source.get("download"):
            continue

        destination = KNOWLEDGE_DIR / source["local_file"]
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists():
            print(f"[SKIP] Already downloaded: {destination.name}")
            continue

        print(f"[DOWNLOAD] {source['title']}")
        try:
            response = requests.get(
                source["url"],
                timeout=45,
                headers={"User-Agent": "CottonSense-Agricultural-Knowledge/1.0"}
            )
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").lower()
            if "pdf" not in content_type and not response.content.startswith(b"%PDF"):
                raise ValueError("The URL did not return a PDF document.")

            destination.write_bytes(response.content)
            print(f"[OK] Saved: {destination}")
        except Exception as exc:
            print(f"[ERROR] {source['id']}: {exc}")

if __name__ == "__main__":
    main()
