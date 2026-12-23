
import json
import re
import torch

from pathlib import Path
from itertools import combinations
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


INPUT_FILE = Path(
    "data/processed/validated_evidence.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/evidence_relationships.jsonl"
)

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

DEVICE = "cpu"

BATCH_SIZE = 4

# Initial experimental thresholds.
CONTRADICTION_THRESHOLD = 0.70
ENTAILMENT_THRESHOLD = 0.70


STOPWORDS = {
    "the", "and", "for", "with", "from", "that",
    "this", "have", "has", "had", "were", "was",
    "are", "been", "being", "into", "their", "they",
    "them", "than", "then", "when", "which", "while",
    "also", "most", "some", "such", "these", "those",
    "patients", "study", "studies", "results",
    "using", "used", "among", "after", "before",
    "during", "between", "within", "through"
}


def load_jsonl(path):

    records = []

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            records.append(json.loads(line))

    return records


def extract_terms(text):

    tokens = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )

    return {
        token for token in tokens
        if len(token) > 2 and token not in STOPWORDS
    }


def find_candidate_pairs(records):

    candidates = []

    for record_a, record_b in combinations(records, 2):

        # Do not compare sentences from the same article.
        if record_a["pmid"] == record_b["pmid"]:
            continue

        # Only compare records sharing at least one
        # broad evidence category.
        categories_a = set(
            record_a.get("claim_categories", [])
        )

        categories_b = set(
            record_b.get("claim_categories", [])
        )

        if not categories_a.intersection(categories_b):
            continue

        terms_a = extract_terms(
            record_a["evidence_text"]
        )

        terms_b = extract_terms(
            record_b["evidence_text"]
        )

        shared_terms = terms_a.intersection(terms_b)

        # Initial lexical candidate filter.
        if len(shared_terms) < 2:
            continue

        candidates.append({
            "record_a": record_a,
            "record_b": record_b,
            "shared_terms": sorted(shared_terms)
        })

    return candidates



def get_label_indices(model):
    id2label = model.config.id2label

    label_indices = {}

    for index, label in id2label.items():
        label = str(label).lower()

        if "contradiction" in label:
            label_indices["contradiction"] = int(index)

        elif "entailment" in label:
            label_indices["entailment"] = int(index)

        elif "neutral" in label:
            label_indices["neutral"] = int(index)

    required_labels = {"contradiction", "entailment", "neutral"}

    if not required_labels.issubset(label_indices):
        raise ValueError(
            f"Could not identify all NLI labels. "
            f"Model id2label: {id2label}"
        )

    return label_indices



def compare_pairs(candidates, tokenizer, model):

    results = []

    # Process each candidate pair in both directions.
    for start in range(0, len(candidates), BATCH_SIZE):

        batch = candidates[
            start:start + BATCH_SIZE
        ]

        input_pairs = []

        for candidate in batch:

            text_a = candidate["record_a"]["evidence_text"]
            text_b = candidate["record_b"]["evidence_text"]

            input_pairs.append((text_a, text_b))
            input_pairs.append((text_b, text_a))

        encoded = tokenizer(
            input_pairs,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.no_grad():

            logits = model(**encoded).logits

            probabilities = torch.softmax(
                logits,
                dim=-1
            ).cpu()

        label_indices = get_label_indices(model)

        for i, candidate in enumerate(batch):

            # Average both directions.
            forward = probabilities[2 * i]
            reverse = probabilities[2 * i + 1]

            contradiction = (
                forward[label_indices["contradiction"]].item()
                + reverse[label_indices["contradiction"]].item()
            ) / 2

            entailment = (
                forward[label_indices["entailment"]].item()
                + reverse[label_indices["entailment"]].item()
            ) / 2

            neutral = (
                forward[label_indices["neutral"]].item()
                + reverse[label_indices["neutral"]].item()
            ) / 2

            if contradiction >= CONTRADICTION_THRESHOLD:
                relationship = "potential_contradiction"

            elif entailment >= ENTAILMENT_THRESHOLD:
                relationship = "potential_agreement"

            else:
                relationship = "unresolved"

            record_a = candidate["record_a"]
            record_b = candidate["record_b"]

            results.append({

                "evidence_a": record_a["evidence_id"],
                "evidence_b": record_b["evidence_id"],

                "pmid_a": record_a["pmid"],
                "pmid_b": record_b["pmid"],

                "text_a": record_a["evidence_text"],
                "text_b": record_b["evidence_text"],

                "shared_terms": candidate["shared_terms"],

                "relationship": relationship,

                "scores": {
                    "contradiction": contradiction,
                    "entailment": entailment,
                    "neutral": neutral
                },

                "requires_human_review": True
            })

    return results


def main():

    print("Loading validated evidence...")

    records = load_jsonl(INPUT_FILE)

    records = [
        record for record in records
        if record.get("validation", {}).get("is_valid")
    ]

    print("Valid evidence records:", len(records))

    print("\nGenerating candidate pairs...")

    candidates = find_candidate_pairs(records)

    print("Candidate pairs:", len(candidates))

    if not candidates:
        print("No candidate pairs found.")
        return

    print("\nLoading NLI model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    print("\nComparing evidence pairs...")

    results = compare_pairs(
        candidates,
        tokenizer,
        model
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    conflicts = sum(
        r["relationship"] == "potential_contradiction"
        for r in results
    )

    agreements = sum(
        r["relationship"] == "potential_agreement"
        for r in results
    )

    unresolved = sum(
        r["relationship"] == "unresolved"
        for r in results
    )

    print("\nEvidence comparison completed.")
    print("Pairs evaluated:", len(results))
    print("Potential contradictions:", conflicts)
    print("Potential agreements:", agreements)
    print("Unresolved pairs:", unresolved)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
