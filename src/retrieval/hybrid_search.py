
import json
import re
import faiss
import numpy as np

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PASSAGE_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)

INDEX_FILE = Path(
    "data/processed/pubmed.index"
)

METADATA_FILE = Path(
    "data/processed/vector_metadata.jsonl"
)

MODEL_NAME = "NeuML/biomedbert-small-embeddings"

RRF_K = 60


def tokenize(text):
    return re.findall(
        r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*",
        text.lower()
    )


def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def reciprocal_rank_fusion(
    rankings,
    k=RRF_K
):
    """
    Combine rankings from multiple retrieval systems.
    """

    fused_scores = {}

    for ranking in rankings:

        for rank, result in enumerate(
            ranking,
            start=1
        ):

            passage_id = result["passage_id"]

            score = 1 / (k + rank)

            fused_scores[passage_id] = (
                fused_scores.get(passage_id, 0) + score
            )

    sorted_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return sorted_results


def main():

    print("Loading passages...")

    passages = load_jsonl(PASSAGE_FILE)

    metadata = load_jsonl(METADATA_FILE)

    if len(passages) != len(metadata):
        raise ValueError(
            "Passage and vector metadata counts differ."
        )

    if any(
        p["passage_id"] != m["passage_id"]
        for p, m in zip(passages, metadata)
    ):
        raise ValueError(
            "Passage ordering does not match vector metadata."
        )

    # -------------------------
    # 1. BM25 retrieval
    # -------------------------

    print("Building BM25 index...")

    corpus = [
        tokenize(
            p["title"] + " " +
            p["section"] + " " +
            p["text"]
        )
        for p in passages
    ]

    bm25 = BM25Okapi(corpus)

    query = input("\nEnter your biomedical question: ").strip()

    if not query:
     raise ValueError("Query cannot be empty.")

    query_tokens = tokenize(query)

    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:10]

    bm25_results = [
        {
            "passage_id": passages[i]["passage_id"],
            "score": float(bm25_scores[i])
        }
        for i in bm25_indices
    ]

    # -------------------------
    # 2. Semantic retrieval
    # -------------------------

    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    index = faiss.read_index(str(INDEX_FILE))

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    semantic_scores, semantic_indices = index.search(
        query_vector,
        min(10, index.ntotal)
    )

    semantic_results = [
        {
            "passage_id": metadata[i]["passage_id"],
            "score": float(semantic_scores[0][rank])
        }
        for rank, i in enumerate(semantic_indices[0])
        if i >= 0
    ]

    # -------------------------
    # 3. Reciprocal Rank Fusion
    # -------------------------

    fused = reciprocal_rank_fusion(
        [bm25_results, semantic_results]
    )

    passage_lookup = {
        p["passage_id"]: p
        for p in passages
    }

    print("\nHYBRID SEARCH RESULTS\n")

    for rank, (passage_id, score) in enumerate(
        fused[:5],
        start=1
    ):

        passage = passage_lookup[passage_id]

        print(f"Rank: {rank}")
        print(f"Passage ID: {passage_id}")
        print(f"RRF Score: {score:.6f}")
        print(f"Section: {passage['section']}")
        print(f"Title: {passage['title']}")
        print(f"Text: {passage['text']}")
        print("-" * 80)


if __name__ == "__main__":
    main()
