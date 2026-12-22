import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


MODEL_NAME = "NeuML/biomedbert-small-embeddings"

INDEX_FILE = Path(
    "data/processed/pubmed.index"
)

METADATA_FILE = Path(
    "data/processed/vector_metadata.jsonl"
)


def load_metadata():

    passages = []

    with METADATA_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            passages.append(json.loads(line))

    return passages


def search(query, top_k=5):

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    passages = load_metadata()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    print("\nQUERY:", query)
    print("\nTOP RESULTS:\n")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if idx < 0:
            continue

        passage = passages[idx]

        print(f"Rank: {rank}")
        print(f"Similarity: {score:.4f}")
        print(f"PMID: {passage['pmid']}")
        print(f"Title: {passage['title']}")
        print(f"Section: {passage['section']}")
        print(f"Passage: {passage['text']}")
        print("-" * 80)


if __name__ == "__main__":

    query = input("\nEnter your biomedical question: ").strip()

    if not query:
     raise ValueError("Query cannot be empty.")

    search(query, top_k=5)