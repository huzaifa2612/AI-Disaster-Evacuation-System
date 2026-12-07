import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
CHUNK_WORDS = 100
OVERLAP_WORDS = 20


def ingest_documents():
    folder = ROOT / "documents"
    manifest_path = folder / "sources.json"
    sources = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if not sources:
        raise ValueError("No document sources found.")

    chunks = []
    page_count = 0

    for filename, source in sorted(sources.items()):
        if (
            Path(filename).name != filename
            or not filename.lower().endswith(".pdf")
        ):
            raise ValueError(
                "Manifest must contain PDF filenames only."
            )

        path = folder / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if digest != source["sha256"]:
            raise ValueError(f"PDF changed: {filename}")

        reader = PdfReader(path)

        if len(reader.pages) != source["pages"]:
            raise ValueError(f"Page count changed: {filename}")

        for page_no, page in enumerate(reader.pages, start=1):
            words = (page.extract_text() or "").split()

            if not words:
                raise ValueError(
                    f"{filename}, page {page_no}: no readable text."
                )

            page_count += 1
            chunk_no = 0

            # Har chunk mein maximum 100 words.
            # Agla chunk pichlay ke 20 words repeat karta hai.
            for start in range(
                0,
                len(words),
                CHUNK_WORDS - OVERLAP_WORDS,
            ):
                chunk_no += 1
                end = min(start + CHUNK_WORDS, len(words))

                chunks.append({
                    "id": (
                        f"{path.stem}-p{page_no}"
                        f"-c{chunk_no}-{digest[:8]}"
                    ),
                    "filename": filename,
                    "title": source["title"],
                    "publisher": source["publisher"],
                    "source_url": source["source_url"],
                    "region": source["region"],
                    "scope_note": source["scope_note"],
                    "source_sha256": digest,
                    "page": page_no,
                    "word_start": start,
                    "word_end": end,
                    "text": " ".join(words[start:end]),
                })

                if end == len(words):
                    break

    assert len({
        chunk["id"] for chunk in chunks
    }) == len(chunks)

    output = ROOT / "rag_data"
    output.mkdir(parents=True, exist_ok=True)

    package = {
        "schema_version": 1,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "documents": len(sources),
        "pages": page_count,
        "source_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "chunks": chunks,
    }

    (output / "chunks.json").write_text(
        json.dumps(package, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Documents:", len(sources))
    print("Pages processed:", page_count)
    print("Chunks created:", len(chunks))
    print("Source and page references: SAVED")
    print("Saved in:", output / "chunks.json")
    print("No model training or answer generation performed.")


if __name__ == "__main__":
    ingest_documents()