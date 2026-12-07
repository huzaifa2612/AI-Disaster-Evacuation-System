import hashlib
import json
from pathlib import Path

import numpy as np

from build_vector_index import MODEL, embed_texts, model_digest

ROOT = Path(__file__).resolve().parent


def load_index():
    folder = ROOT / "rag_data"
    chunks_path = folder / "chunks.json"
    vectors_path = folder / "vectors.npy"

    metadata = json.loads(
        (folder / "index.json").read_text(encoding="utf-8")
    )

    # Badlay huay chunks ke saath puranay vectors use na hon.
    for path, field in [
        (chunks_path, "chunks_sha256"),
        (vectors_path, "vectors_sha256"),
    ]:
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        if actual_hash != metadata[field]:
            raise ValueError(
                "Index files changed. Rebuild the vector index."
            )

    package = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )
    chunks = package["chunks"]
    vectors = np.load(vectors_path, allow_pickle=False)

    if [chunk["id"] for chunk in chunks] != metadata["chunk_ids"]:
        raise ValueError("Chunk order does not match vectors.")

    if (
        vectors.shape != (len(chunks), metadata["dimensions"])
        or not np.isfinite(vectors).all()
        or not np.allclose(
            np.linalg.norm(vectors, axis=1),
            1,
            atol=1e-5,
        )
    ):
        raise ValueError("Invalid saved vectors.")

    # References ko original PDF ke saath verify karo.
    checked = set()

    for chunk in chunks:
        filename = chunk["filename"]

        if Path(filename).name != filename:
            raise ValueError("Invalid source filename.")

        if filename not in checked:
            path = ROOT / "documents" / filename
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            if actual_hash != chunk["source_sha256"]:
                raise ValueError(
                    f"Source PDF changed: {filename}"
                )

            checked.add(filename)

    if (
        metadata["model"] != MODEL
        or metadata["model_digest"] != model_digest()
    ):
        raise ValueError(
            "Embedding model changed. Rebuild the vector index."
        )

    return chunks, vectors


def retrieve(question, top_k=2):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    chunks, vectors = load_index()
    query_vector = embed_texts([question.strip()])[0]

    if query_vector.shape != (vectors.shape[1],):
        raise ValueError(
            "Question and document vector dimensions differ."
        )

    # Normalized vectors ka dot product = cosine similarity.
    scores = np.clip(vectors @ query_vector, -1, 1)
    order = np.argsort(-scores, kind="stable")[:top_k]

    return [
        {
            **chunks[int(index)],
            "score": float(scores[index]),
        }
        for index in order
    ]


if __name__ == "__main__":
    question = "Where should I go before flooding begins?"
    print("Question:", question, flush=True)

    # Ab 4 results retrieve honge.
    hits = retrieve(question, top_k=4)

    for rank, hit in enumerate(hits, start=1):
        print(
            f"\nResult {rank} | Similarity: {hit['score']:.3f}"
        )
        print(
            "Document:", hit["title"],
            "| Page:", hit["page"],
        )

        # Preview ki bajaye chunk ka poora text dikhao.
        print("Text:", hit["text"])
        print("Source:", hit["source_url"])

    output = {
        "question": question,
        "embedding_model": MODEL,
        "score_note": (
            "Cosine similarity; not answer accuracy or probability."
        ),
        "hits": hits,
    }

    (ROOT / "rag_data" / "retrieval_example.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        "\nRetrieval completed; answer generation has not run yet."
    )