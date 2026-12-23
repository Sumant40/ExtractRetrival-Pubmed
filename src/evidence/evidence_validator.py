
import json

from pathlib import Path


INPUT_FILE = Path(
    "data/processed/classified_evidence.jsonl"
)

PASSAGE_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/validated_evidence.jsonl"
)


def load_jsonl(path):

    records = []

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            records.append(json.loads(line))

    return records


def main():

    evidence_records = load_jsonl(INPUT_FILE)
    passages = load_jsonl(PASSAGE_FILE)

    passage_lookup = {
        p["passage_id"]: p
        for p in passages
    }

    valid_count = 0
    invalid_count = 0

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as outfile:

        for record in evidence_records:

            errors = []

            passage_id = record.get("passage_id")

            pmid = record.get("pmid")

            evidence_text = record.get(
                "evidence_text", ""
            )

            # Check required fields.
            if not record.get("evidence_id"):
                errors.append("Missing evidence ID")

            if not pmid:
                errors.append("Missing PMID")

            if not evidence_text.strip():
                errors.append("Empty evidence text")

            # Check parent passage.
            passage = passage_lookup.get(passage_id)

            if passage is None:

                errors.append(
                    "Parent passage not found"
                )

            else:

                if passage.get("pmid") != pmid:

                    errors.append(
                        "PMID does not match parent passage"
                    )

                # Verify that the extracted sentence
                # occurs in its original passage.
                normalized_passage = " ".join(
                    passage["text"].split()
                )

                normalized_evidence = " ".join(
                    evidence_text.split()
                )

                if normalized_evidence not in normalized_passage:

                    errors.append(
                        "Evidence text not found in parent passage"
                    )

            record["validation"] = {
                "is_valid": len(errors) == 0,
                "errors": errors
            }

            if errors:
                invalid_count += 1
            else:
                valid_count += 1

            outfile.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("Evidence validation completed.")
    print("Total records:", len(evidence_records))
    print("Valid records:", valid_count)
    print("Invalid records:", invalid_count)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
