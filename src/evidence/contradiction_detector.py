
import json
import re
from itertools import combinations
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("data/processed/validated_evidence.jsonl")
OUTPUT_FILE = Path("data/processed/evidence_relationships.jsonl")

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

BATCH_SIZE = 4
NLI_THRESHOLD = 0.70

COMPARABLE_CATEGORIES = {
    "molecular_mechanism",
    "genetic_mutation",
    "clinical_outcome",
    "treatment_response"
}

# Generic words that should not count as meaningful
# biomedical overlap.
STOPWORDS = {
    "about", "above", "after", "again", "against",
    "also", "among", "been", "before", "being",
    "between", "both", "could", "during", "each",
    "from", "further", "have", "having", "here",
    "into", "more", "most", "other", "over",
    "same", "such", "than", "that", "their",
    "them", "then", "there", "these", "they",
    "this", "those", "through", "under", "upon",
    "using", "very", "were", "what", "when",
    "where", "which", "while", "with", "within",
    "would", "study", "studies", "result", "results",
    "conclusion", "conclusions", "patients",
    "patient", "clinical", "significant",
    "significantly", "associated", "association",
    "data", "review", "reviews", "month", "months",
    "year", "years", "currently", "reported",
    "reports", "observed", "showed", "demonstrated",
    "found", "findings", "using", "used"
}


# --------------------------------------------------
# FILE HANDLING
# --------------------------------------------------

def load_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                print(
                    f"Skipping invalid JSON at line "
                    f"{line_number}: {error}"
                )

    return records


def save_jsonl(records, file_path):
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------
# TEXT PROCESSING
# --------------------------------------------------

def extract_meaningful_terms(text):
    """
    Extract meaningful terms for initial lexical filtering.

    This is a lightweight filter, not biomedical entity
    recognition.
    """

    words = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9-]{2,}\b",
        text.lower()
    )

    meaningful_terms = {
        word
        for word in words
        if word not in STOPWORDS
        and len(word) >= 4
        and not word.isdigit()
    }

    return meaningful_terms


# --------------------------------------------------
# CANDIDATE PAIR GENERATION
# --------------------------------------------------

def find_candidate_pairs(records):

    candidate_pairs = []

    for a, b in combinations(records, 2):

        # Compare evidence from different publications.
        if a.get("pmid") == b.get("pmid"):
            continue

        # --------------------------------------------------
        # 1. Comparable category matching
        # --------------------------------------------------

        categories_a = set(a.get("claim_categories", []))
        categories_b = set(b.get("claim_categories", []))

        shared_categories = (
            categories_a
            & categories_b
            & COMPARABLE_CATEGORIES
        )

        if not shared_categories:
            continue

        # --------------------------------------------------
        # 2. Meaningful lexical overlap
        # --------------------------------------------------

        terms_a = extract_meaningful_terms(
            a.get("evidence_text", "")
        )

        terms_b = extract_meaningful_terms(
            b.get("evidence_text", "")
        )

        shared_terms = terms_a & terms_b

        # Require at least two meaningful shared terms.
        if len(shared_terms) < 2:
            continue

        candidate_pairs.append({
            "evidence_a": a["evidence_id"],
            "evidence_b": b["evidence_id"],

            "pmid_a": a["pmid"],
            "pmid_b": b["pmid"],

            "text_a": a["evidence_text"],
            "text_b": b["evidence_text"],

            "shared_terms": sorted(shared_terms),
            "shared_categories": sorted(shared_categories)
        })

    return candidate_pairs


# --------------------------------------------------
# NLI LABEL MAPPING
# --------------------------------------------------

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

    required_labels = {
        "contradiction",
        "entailment",
        "neutral"
    }

    if not required_labels.issubset(label_indices):

        raise ValueError(
            "Could not identify all NLI labels. "
            f"Model id2label: {id2label}"
        )

    print("\nNLI label mapping:")
    print(label_indices)

    return label_indices


# --------------------------------------------------
# NLI MODEL LOADING
# --------------------------------------------------

def load_nli_model():

    print("\nLoading NLI model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    print(f"NLI model loaded on: {device}")

    return tokenizer, model, device


# --------------------------------------------------
# NLI COMPARISON
# --------------------------------------------------

def compare_pairs(
    candidate_pairs,
    tokenizer,
    model,
    device
):

    results = []

    label_indices = get_label_indices(model)

    print("\nComparing evidence pairs...")

    for start in range(0, len(candidate_pairs), BATCH_SIZE):

        batch = candidate_pairs[
            start:start + BATCH_SIZE
        ]

        # Compare both directions to reduce
        # sensitivity to premise/hypothesis ordering.
        text_pairs = []

        for pair in batch:

            text_pairs.append((
                pair["text_a"],
                pair["text_b"]
            ))

            text_pairs.append((
                pair["text_b"],
                pair["text_a"]
            ))

        encoded = tokenizer(
            text_pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():

            outputs = model(**encoded)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

        probabilities = probabilities.cpu()

        # Process the forward and reverse predictions.
        for i, pair in enumerate(batch):

            forward = probabilities[i * 2]
            reverse = probabilities[i * 2 + 1]

            # Average the two directional predictions.
            averaged = (forward + reverse) / 2

            contradiction_score = averaged[
                label_indices["contradiction"]
            ].item()

            entailment_score = averaged[
                label_indices["entailment"]
            ].item()

            neutral_score = averaged[
                label_indices["neutral"]
            ].item()

            # --------------------------------------------------
            # Relationship classification
            # --------------------------------------------------

            if contradiction_score >= NLI_THRESHOLD:

                relationship = "NLI_conflict_candidate"

            elif entailment_score >= NLI_THRESHOLD:

                relationship = "potential_agreement"

            else:

                relationship = "unresolved"

            result = {
                **pair,

                "relationship": relationship,

                "scores": {
                    "contradiction": contradiction_score,
                    "entailment": entailment_score,
                    "neutral": neutral_score
                },

                "requires_human_review": True
            }

            results.append(result)

        completed = min(
            start + BATCH_SIZE,
            len(candidate_pairs)
        )

        print(
            f"Processed {completed}/"
            f"{len(candidate_pairs)} candidate pairs"
        )

    return results


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

def print_summary(results):

    contradictions = sum(
        1 for r in results
        if r["relationship"] == "NLI_conflict_candidate"
    )

    agreements = sum(
        1 for r in results
        if r["relationship"] == "potential_agreement"
    )

    unresolved = sum(
        1 for r in results
        if r["relationship"] == "unresolved"
    )

    print("\nEvidence comparison completed.")

    print(f"Pairs evaluated: {len(results)}")
    print(f"Potential contradictions: {contradictions}")
    print(f"Potential agreements: {agreements}")
    print(f"Unresolved pairs: {unresolved}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading validated evidence...")

    records = load_jsonl(INPUT_FILE)

    valid_records = [
        record
        for record in records
        if record.get("validation", {}).get("is_valid", False)
    ]

    print(
        f"Valid evidence records: {len(valid_records)}"
    )

    print("\nGenerating candidate pairs...")

    candidates = find_candidate_pairs(valid_records)

    print(f"Candidate pairs: {len(candidates)}")

    if not candidates:

        print(
            "No candidate pairs found. "
            "Check category and lexical filtering."
        )

        save_jsonl([], OUTPUT_FILE)
        return

    tokenizer, model, device = load_nli_model()

    results = compare_pairs(
        candidates,
        tokenizer,
        model,
        device
    )

    save_jsonl(results, OUTPUT_FILE)

    print_summary(results)

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
