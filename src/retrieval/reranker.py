
import json
import re
import torch
import faiss

from pathlib import Path
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer


# -------------------------
# Configuration
# -------------------------

PASSAGE_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)

INDEX_FILE = Path(
    "data/processed/pubmed.index"
)

METADATA_FILE = Path(
    "data/processed/vector_metadata.jsonl"
)

EMBEDDING_MODEL = (
    "NeuML/biomedbert-small-embeddings"
)

RERANKER_MODEL = (
    "ncbi/MedCPT-Cross-Encoder"
)

RRF_K = 60
RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5

DEVICE = "cpu"


# -------------------------
# Load data
# -------------------------

def load_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


# -------------------------
# BM25 retrieval
# -------------------------

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*",
        text.lower()
    )


def retrieve_bm25(query, passages):

    corpus = [
        tokenize(
            p["title"] + " " +
            p["section"] + " " +
            p["text"]
        )
        for p in passages
    ]

    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(tokenize(query))

    indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:RETRIEVAL_TOP_K]

    return [
        {
            "passage_id": passages[i]["passage_id"],
            "score": float(scores[i])
        }
        for i in indices
    ]


# -------------------------
# Semantic retrieval
# -------------------------

def retrieve_semantic(query, passages, index, model):

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_vector,
        min(RETRIEVAL_TOP_K, index.ntotal)
    )

    return [
        {
            "passage_id": passages[i]["passage_id"],
            "score": float(scores[0][rank])
        }
        for rank, i in enumerate(indices[0])
        if i >= 0
    ]


# -------------------------
# Reciprocal Rank Fusion
# -------------------------

def reciprocal_rank_fusion(rankings):

    fused_scores = {}

    for ranking in rankings:

        for rank, result in enumerate(ranking, start=1):

            passage_id = result["passage_id"]

            fused_scores[passage_id] = (
                fused_scores.get(passage_id, 0)
                + 1 / (RRF_K + rank)
            )

    return sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


# -------------------------
# Cross-encoder reranking
# -------------------------

def rerank_candidates(
    query,
    candidates,
    tokenizer,
    reranker
):

    pairs = [
        (
            query,
            (
                f"Title: {p['title']}. "
                f"Section: {p['section']}. "
                f"Passage: {p['text']}"
            )
        )
        for p in candidates
    ]

    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = reranker(**inputs)

        scores = outputs.logits.squeeze(-1)

    scores = scores.cpu().numpy()

    reranked = []

    for passage, score in zip(candidates, scores):

        result = passage.copy()

        result["reranker_score"] = float(score)

        reranked.append(result)

    reranked.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return reranked


# -------------------------
# Main
# -------------------------

def main():

    query = input(
        "\nEnter your biomedical question: "
    ).strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    print("\nLoading passages...")

    passages = load_jsonl(PASSAGE_FILE)

    metadata = load_jsonl(METADATA_FILE)

    if len(passages) != len(metadata):
        raise ValueError("Metadata count mismatch.")

    if any(
        p["passage_id"] != m["passage_id"]
        for p, m in zip(passages, metadata)
    ):
        raise ValueError("Passage ordering mismatch.")

    passage_lookup = {
        p["passage_id"]: p
        for p in passages
    }

    # Load semantic retrieval components.
    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE
    )

    index = faiss.read_index(str(INDEX_FILE))

    # Run both retrieval methods.
    print("Running BM25...")

    bm25_results = retrieve_bm25(
        query,
        passages
    )

    print("Running semantic retrieval...")

    semantic_results = retrieve_semantic(
        query,
        metadata,
        index,
        embedding_model
    )

    # Fuse rankings.
    print("Applying Reciprocal Rank Fusion...")

    fused = reciprocal_rank_fusion(
        [bm25_results, semantic_results]
    )

    # Select candidates for reranking.
    candidates = [
        passage_lookup[passage_id]
        for passage_id, _ in fused[:RETRIEVAL_TOP_K]
    ]

    print("Candidates selected:", len(candidates))

    # Load cross-encoder.
    print("\nLoading MedCPT cross-encoder...")

    tokenizer = AutoTokenizer.from_pretrained(
        RERANKER_MODEL
    )

    reranker = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_MODEL
    )

    reranker.to(DEVICE)
    reranker.eval()

    # Rerank.
    print("Reranking candidates...")

    results = rerank_candidates(
        query,
        candidates,
        tokenizer,
        reranker
    )

    # Display results.
    print("\nFINAL RERANKED RESULTS\n")

    for rank, result in enumerate(
        results[:FINAL_TOP_K],
        start=1
    ):

        print(f"Rank: {rank}")
        print(f"Passage ID: {result['passage_id']}")
        print(
            f"Reranker score: "
            f"{result['reranker_score']:.4f}"
        )
        print(f"PMID: {result['pmid']}")
        print(f"Section: {result['section']}")
        print(f"Title: {result['title']}")
        print(f"Evidence: {result['text']}")
        print("-" * 80)


if __name__ == "__main__":
    main()
