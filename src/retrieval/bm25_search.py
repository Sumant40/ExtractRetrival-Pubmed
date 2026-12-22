
import json
import re

from pathlib import Path
from rank_bm25 import BM25Okapi


PASSAGE_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)


def tokenize(text):
    """
    Tokenize biomedical text while preserving
    useful terms such as BTK, PLCG2 and ibrutinib.
    """
    return re.findall(
        r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*",
        text.lower()
    )


def load_passages():
    passages = []

    with PASSAGE_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            passages.append(json.loads(line))

    return passages


def build_bm25(passages):

    corpus = [
        tokenize(
            passage["title"] + " " +
            passage["section"] + " " +
            passage["text"]
        )
        for passage in passages
    ]

    return BM25Okapi(corpus)


def search_bm25(query, model, passages, top_k=5):

    query_tokens = tokenize(query)

    scores = model.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for index in ranked_indices:

        passage = passages[index]

        results.append({
            "passage_id": passage["passage_id"],
            "pmid": passage["pmid"],
            "title": passage["title"],
            "section": passage["section"],
            "text": passage["text"],
            "score": float(scores[index])
        })

    return results


if __name__ == "__main__":

    passages = load_passages()

    bm25 = build_bm25(passages)

    query = input("\nEnter your biomedical question: ").strip()

    if not query:
     raise ValueError("Query cannot be empty.")

    results = search_bm25(
        query,
        bm25,
        passages,
        top_k=5
    )

    print("\nBM25 SEARCH RESULTS\n")

    for rank, result in enumerate(results, start=1):

        print(f"Rank: {rank}")
        print(f"Passage ID: {result['passage_id']}")
        print(f"BM25 Score: {result['score']:.4f}")
        print(f"Section: {result['section']}")
        print(f"Title: {result['title']}")
        print(f"Text: {result['text']}")
        print("-" * 80)
