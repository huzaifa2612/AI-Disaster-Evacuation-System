import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "all-minilm:22m"
BASE_URL = "http://127.0.0.1:11434"


def request_json(endpoint, payload=None):
    request = Request(
        BASE_URL + endpoint,
        data=(
            None if payload is None
            else json.dumps(payload).encode("utf-8")
        ),
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )

    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama HTTP {error.code}: {detail}"
        ) from error


def model_digest():
    for model in request_json("/api/tags")["models"]:
        if model["name"] == MODEL:
            return model["digest"]

    raise ValueError(f"Model not installed: {MODEL}")


def embed_texts(texts):
    result = request_json(
        "/api/embed",
        {
            "model": MODEL,
            "input": texts,
            "truncate": False,
            "keep_alive": "0",
            "options": {"num_ctx": 256},
        },
    )

    vectors = np.asarray(
        result["embeddings"], dtype=np.float32
    )

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(texts)
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid embedding response.")

    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    if (norms <= 0).any():
        raise ValueError("Zero embedding received.")

    return vectors / norms


def build_index():
    folder = ROOT / "rag_data"
    chunks_path = folder / "chunks.json"

    package = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )
    chunks = package["chunks"]

    if not chunks:
        raise ValueError("No document chunks found.")

    manifest = ROOT / "documents" / "sources.json"
    current_hash = hashlib.sha256(
        manifest.read_bytes()
    ).hexdigest()

    if current_hash != package["source_manifest_sha256"]:
        raise ValueError(
            "Sources changed. Run ingest_documents.py first."
        )

    digest = model_digest()

    print("Generating local embeddings...", flush=True)
    vectors = embed_texts([
        chunk["text"] for chunk in chunks
    ])

    vector_path = folder / "vectors.npy"
    np.save(vector_path, vectors, allow_pickle=False)

    metadata = {
        "model": MODEL,
        "model_digest": digest,
        "dimensions": int(vectors.shape[1]),
        "chunk_ids": [chunk["id"] for chunk in chunks],
        "chunks_sha256": hashlib.sha256(
            chunks_path.read_bytes()
        ).hexdigest(),
        "vectors_sha256": hashlib.sha256(
            vector_path.read_bytes()
        ).hexdigest(),
        "normalization": "L2 unit vectors for cosine similarity",
    }

    (folder / "index.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Embedded chunks:", len(chunks))
    print("Vector dimensions:", vectors.shape[1])
    print("Vector checks: PASS")
    print("Saved: rag_data/vectors.npy")
    print("Saved: rag_data/index.json")
    print("Answer generation has not run yet.")


if __name__ == "__main__":
    build_index()