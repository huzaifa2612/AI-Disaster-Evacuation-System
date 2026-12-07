import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent

URL = (
    "https://www.redcross.org/content/dam/redcross/get-help/"
    "pdfs/flood/EN_Flood-Preparedness-Checklist.pdf"
)


def download_guide():
    request = Request(
        URL,
        headers={"User-Agent": "AI-Semester-Project/1.0"},
    )

    with urlopen(request, timeout=60) as response:
        content = response.read()

    if not content.startswith(b"%PDF-"):
        raise ValueError("Website did not return a PDF.")

    # Download ke baad readable text check karo.
    reader = PdfReader(BytesIO(content))

    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if len(text.strip()) < 100:
            raise ValueError(
                f"Page {number} needs a text extraction review."
            )

    folder = ROOT / "documents"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "redcross_flood.pdf"
    path.write_bytes(content)

    # Source URL bhi save karo taake answers mein reference de saken.
    manifest_path = folder / "sources.json"

    sources = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )

    sources[path.name] = {
        "title": "Flood Preparedness Checklist",
        "publisher": "American Red Cross",
        "source_url": URL,
        "region": "United States",
        "scope_note": (
            "Educational reference; "
            "not Pakistan-specific official instructions."
        ),
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(content).hexdigest(),
        "pages": len(reader.pages),
    }

    manifest_path.write_text(
        json.dumps(sources, indent=2),
        encoding="utf-8",
    )

    print("Downloaded:", path.name)
    print("Pages:", len(reader.pages))
    print("PDF text check: PASS")
    print("Source reference saved: documents/sources.json")
    print("Saved in:", folder)


if __name__ == "__main__":
    download_guide()