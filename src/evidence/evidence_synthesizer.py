
import json
import re
from pathlib import Path
from collections import defaultdict


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/validated_evidence.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/evidence_groups.jsonl"
)

UNMATCHED_FILE = Path(
    "data/processed/unmatched_evidence.jsonl"
)


# --------------------------------------------------
# SCIENTIFIC TOPIC DEFINITIONS
# --------------------------------------------------

TOPIC_KEYWORDS = {

    "BTK inhibitor resistance": [
        r"\bibrutinib resistance\b",
        r"\bresistance to ibrutinib\b",
        r"\bBTK inhibitor resistance\b",
        r"\bBTKi resistance\b",
        r"\bresistant to BTK inhibitors\b",
        r"\bdrug resistance\b",
        r"\bacquired resistance\b"
    ],

    "BTK mutations": [
        r"\bC481S\b",
        r"\bC418S\b",
        r"\bT474\b",
        r"\bL528W\b",
        r"\bBTK mutation\b",
        r"\bBTK mutations\b",
        r"\bBTK variants\b",
        r"\bPLCG2 mutations\b"
    ],

    "BCR signaling pathway": [
        r"\bB-cell receptor\b",
        r"\bBCR signaling\b",
        r"\bB-cell receptor signaling\b",
        r"\bPLCG2\b",
        r"\bdownstream signaling\b"
    ],

    "Ibrutinib pharmacological mechanism": [
      r"\bcovalent binding\b",
      r"\bcovalently binds?\b",
      r"\birreversible inhibitor\b",
      r"\birreversible inhibition\b",
      r"\breversible inhibition\b",
      r"\bkinase inhibition\b",
      r"\bATP-binding site\b",
      r"\bBTK inhibition\b",
      r"\btarget engagement\b"
    ],

    "Venetoclax combination therapy": [
        r"\bvenetoclax\b",
        r"\bibrutinib-venetoclax\b",
        r"\bBTK inhibitor combination\b",
        r"\bcombination therapy\b"
    ],

    "Clinical outcomes and relapse": [
        r"\bprogression-free survival\b",
        r"\boverall survival\b",
        r"\bdisease progression\b",
        r"\brelapse\b",
        r"\bremission\b",
        r"\bclinical response\b",
        r"\btreatment response\b"
    ],

    "Measurable residual disease": [
        r"\bmeasurable residual disease\b",
        r"\bMRD\b",
        r"\bminimal residual disease\b"
    ],

    "Chemoimmunotherapy": [
        r"\bchemoimmunotherapy\b",
        r"\bfludarabine\b",
        r"\bcyclophosphamide\b",
        r"\brituximab\b",
        r"\bFCR\b"
    ],

    "Chronic lymphocytic leukemia": [
        r"\bchronic lymphocytic leukemia\b",
        r"\bchronic lymphocytic leukaemia\b",
        r"\bCLL\b"
    ]
}


# Compile patterns once.
COMPILED_TOPICS = {

    topic: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]

    for topic, patterns in TOPIC_KEYWORDS.items()
}


# --------------------------------------------------
# LOAD EVIDENCE
# --------------------------------------------------

def load_evidence():

    records = []

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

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


# --------------------------------------------------
# VALIDATION FILTER
# --------------------------------------------------

def filter_valid_evidence(records):

    valid_records = []

    for record in records:

        validation = record.get("validation", {})

        if validation.get("is_valid", False):

            valid_records.append(record)

    return valid_records


# --------------------------------------------------
# TOPIC IDENTIFICATION
# --------------------------------------------------

def identify_topics(text):

    matched_topics = []

    for topic, patterns in COMPILED_TOPICS.items():

        for pattern in patterns:

            if pattern.search(text):

                matched_topics.append(topic)

                # One match is sufficient for this topic.
                break

    return matched_topics


# --------------------------------------------------
# STRUCTURED EVIDENCE REPRESENTATION
# --------------------------------------------------

def create_evidence_item(record):

    return {

        "evidence_id": record.get("evidence_id"),

        "passage_id": record.get("passage_id"),

        "pmid": record.get("pmid"),

        "title": record.get("title"),

        "publication_year": record.get(
            "publication_year"
        ),

        "section": record.get("section"),

        "evidence_text": record.get("evidence_text"),

        "claim_categories": record.get(
            "claim_categories", []
        ),

        "source": record.get("source"),

        "doi": record.get("doi")

    }


# --------------------------------------------------
# GROUP EVIDENCE
# --------------------------------------------------

def group_evidence(records):

    groups = defaultdict(list)

    unmatched = []

    for record in records:

        evidence_text = record.get(
            "evidence_text", ""
        )

        if not evidence_text.strip():

            unmatched.append(record)
            continue

        matched_topics = identify_topics(
            evidence_text
        )

        if not matched_topics:

            unmatched.append(record)
            continue

        evidence_item = create_evidence_item(
            record
        )

        # An evidence statement can belong to
        # multiple scientific topics.
        for topic in matched_topics:

            groups[topic].append(evidence_item)

    return groups, unmatched


# --------------------------------------------------
# SAVE STRUCTURED GROUPS
# --------------------------------------------------

def save_groups(groups):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for topic, evidence_items in sorted(
            groups.items()
        ):

            group_record = {

                "topic_id": re.sub(
                    r"[^a-z0-9]+",
                    "_",
                    topic.lower()
                ).strip("_"),

                "topic": topic,

                "evidence_count": len(evidence_items),

                "unique_publications": len({
                    item["pmid"]
                    for item in evidence_items
                    if item["pmid"]
                }),

                "evidence": evidence_items

            }

            file.write(
                json.dumps(
                    group_record,
                    ensure_ascii=False
                ) + "\n"
            )


# --------------------------------------------------
# SAVE UNMATCHED EVIDENCE
# --------------------------------------------------

def save_unmatched(records):

    UNMATCHED_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        UNMATCHED_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# --------------------------------------------------
# DISPLAY SUMMARY
# --------------------------------------------------

def print_summary(groups, unmatched, total):

    print("\nSTRUCTURED EVIDENCE GROUPING")
    print("=" * 50)

    print(f"Total validated evidence: {total}")

    total_assignments = sum(
        len(items)
        for items in groups.values()
    )

    print(
        f"Total topic assignments: {total_assignments}"
    )

    print(
        f"Unique topics identified: {len(groups)}"
    )

    print(
        f"Unmatched evidence records: {len(unmatched)}"
    )

    print("\nTOPIC DISTRIBUTION")
    print("-" * 50)

    for topic, items in sorted(
        groups.items(),
        key=lambda item: len(item[1]),
        reverse=True
    ):

        unique_pmids = len({
            item["pmid"]
            for item in items
            if item["pmid"]
        })

        print(f"\nTopic: {topic}")
        print(f"Evidence records: {len(items)}")
        print(f"Unique publications: {unique_pmids}")

    print("\nOUTPUT FILES")
    print(f"Groups: {OUTPUT_FILE}")
    print(f"Unmatched: {UNMATCHED_FILE}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading validated evidence...")

    records = load_evidence()

    print(f"Total records loaded: {len(records)}")

    valid_records = filter_valid_evidence(
        records
    )

    print(
        f"Valid evidence records: {len(valid_records)}"
    )

    print("\nIdentifying scientific topics...")

    groups, unmatched = group_evidence(
        valid_records
    )

    print("\nSaving structured evidence...")

    save_groups(groups)

    save_unmatched(unmatched)

    print_summary(
        groups,
        unmatched,
        len(valid_records)
    )


if __name__ == "__main__":

    main()
