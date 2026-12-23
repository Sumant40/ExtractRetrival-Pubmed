
import json
import re

from pathlib import Path


INPUT_FILE = Path(
    "data/processed/evidence_records.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/classified_evidence.jsonl"
)


# Classification patterns
CLASSIFICATION_RULES = {

    "molecular_mechanism": [
        r"\bmechanism\b",
        r"\bsignaling\b",
        r"\bsignalling\b",
        r"\bpathway\b",
        r"\bactivation\b",
        r"\binhibition\b",
        r"\bproliferation\b"
    ],

    "genetic_mutation": [
        r"\bmutation\b",
        r"\bmutations\b",
        r"\bvariant\b",
        r"\bvariants\b",
        r"\bC481S\b",
        r"\bPLCG2\b",
        r"\bBTK\b"
    ],

    "clinical_outcome": [
        r"\bsurvival\b",
        r"\bmortality\b",
        r"\bprogression-free\b",
        r"\bresponse rate\b",
        r"\brelapse\b",
        r"\bdeath\b"
    ],

    "treatment_response": [
        r"\bresistance\b",
        r"\bsensitive\b",
        r"\bresistant\b",
        r"\btreatment response\b",
        r"\btherapeutic response\b"
    ],

    "methodology": [
        r"\brandomly assigned\b",
        r"\bmulticenter\b",
        r"\bclinical trial\b",
        r"\bretrospective\b",
        r"\bprospective\b",
        r"\bcohort\b"
    ],

    "association": [
        r"\bassociated with\b",
        r"\bcorrelated with\b",
        r"\blinked to\b",
        r"\brelated to\b"
    ]
}


def classify_claim(text):

    text_lower = text.lower()

    matched_categories = []

    for category, patterns in CLASSIFICATION_RULES.items():

        for pattern in patterns:

            if re.search(pattern, text_lower):

                matched_categories.append(category)

                break

    if not matched_categories:
        matched_categories.append("other")

    return matched_categories


def main():

    total = 0

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as infile, OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as outfile:

        for line in infile:

            record = json.loads(line)

            categories = classify_claim(
                record["evidence_text"]
            )

            record["claim_categories"] = categories

            outfile.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            total += 1

    print("Classification completed.")
    print("Records classified:", total)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
