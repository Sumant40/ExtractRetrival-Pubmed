import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


MODEL_NAME = "NeuML/biomedbert-small-embeddings"

INPUT_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)

INDEX_FILE = Path(
    "data/processed/pubmed.index"
)

METADATA_FILE = Path(
    "data/processed/vector_metadata.jsonl"
)


def load_passages():

    passages = []

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            passages.append(json.loads(line))

    return passages


def main():

    print("Loading passages...")

    passages = load_passages()

    print("Total passages:", len(passages))

    # Include article title and section as context.
    texts = [
        (
            f"Title: {p['title']}. "
            f"Section: {p['section']}. "
            f"Text: {p['text']}"
        )
        for p in passages
    ]

    print("\nLoading biomedical embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=4,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    print("Embedding shape:", embeddings.shape)

    # Create FAISS index using inner product.
    # Since vectors are normalized, inner product = cosine similarity.

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save index.
    INDEX_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    # Save metadata in exactly the same order as vectors.
    with METADATA_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        for passage in passages:

            file.write(
                json.dumps(
                    passage,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nIndex created successfully.")
    print("Vector count:", index.ntotal)
    print("Vector dimensions:", dimension)
    print("Index saved:", INDEX_FILE)
    print("Metadata saved:", METADATA_FILE)


if __name__ == "__main__":
    main()