
import json
import re
from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/validated_evidence.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/study_contexts.jsonl"
)


# --------------------------------------------------
# CONTEXT EXTRACTION PATTERNS
# --------------------------------------------------

POPULATION_PATTERNS = [
    r"patients with [^,.]+",
    r"individuals with [^,.]+",
    r"subjects with [^,.]+",
    r"participants with [^,.]+",
    r"patients receiving [^,.]+"
]

INTERVENTION_PATTERNS = [
    r"ibrutinib[- ]venetoclax",
    r"ibrutinib",
    r"venetoclax",
    r"acalabrutinib",
    r"zanubrutinib",
    r"fludarabine[- ]cyclophosphamide[- ]rituximab",
    r"\bFCR\b",
    r"chemoimmunotherapy",
    r"BTK inhibitors?"
]

COMPARATOR_PATTERNS = [
    r"compared with [^,.]+",
    r"compared to [^,.]+",
    r"versus [^,.]+",
    r"\bvs\.? [^,.]+",
    r"as compared with [^,.]+"
]

OUTCOME_PATTERNS = [
    r"progression-free survival",
    r"overall survival",
    r"disease progression",
    r"relapse",
    r"remission",
    r"treatment response",
    r"clinical response",
    r"measurable residual disease",
    r"minimal residual disease",
    r"adverse events",
    r"toxicity",
    r"mortality"
]

STUDY_DESIGN_PATTERNS = [
    r"phase\s+(?:I{1,3}|IV|[1-4])\s+(?:clinical\s+)?trial",
    r"randomized controlled trial",
    r"randomised controlled trial",
    r"randomized trial",
    r"randomised trial",
    r"retrospective study",
    r"prospective study",
    r"cohort study",
    r"case-control study",
    r"systematic review",
    r"meta-analysis",
    r"clinical trial"
]


# --------------------------------------------------
# GENERAL EXTRACTION
# --------------------------------------------------

def extract_matches(text, patterns):

    matches = []

    for pattern in patterns:

        found = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        for item in found:

            normalized = (
                item.strip()
                if isinstance(item, str)
                else item[0]
            )

            if normalized and normalized not in matches:
                matches.append(normalized)

    return matches


def extract_population(text):

    return extract_matches(
        text,
        POPULATION_PATTERNS
    )



def extract_intervention(text):

    # First identify treatment comparisons.
    comparison_pattern = (
        r"(?P<intervention>"
        r"[\w-]+(?:\s*[-+]\s*[\w-]+)*"
        r")\s+"
        r"(?:was|were)?\s*"
        r"(?:superior|inferior|equivalent|noninferior)"
        r"\s+to\s+"
        r"(?P<comparator>"
        r"[\w-]+(?:\s*[-+]\s*[\w-]+)*"
        r")"
    )

    match = re.search(
        comparison_pattern,
        text,
        flags=re.IGNORECASE
    )

    if match:
        return [match.group("intervention")]

    return extract_matches(
        text,
        INTERVENTION_PATTERNS
    )


def extract_comparator(text):

    patterns = [
        r"compared with [^,.]+",
        r"compared to [^,.]+",
        r"as compared with [^,.]+",
        r"versus [^,.]+",
        r"\bvs\.? [^,.]+",
        r"superior to [^,.]+",
        r"inferior to [^,.]+",
        r"equivalent to [^,.]+",
        r"noninferior to [^,.]+"
    ]

    return extract_matches(text, patterns)



def extract_outcomes(text):

    return extract_matches(
        text,
        OUTCOME_PATTERNS
    )


def extract_study_design(text):

    return extract_matches(
        text,
        STUDY_DESIGN_PATTERNS
    )


# --------------------------------------------------
# CONTEXT EXTRACTION
# --------------------------------------------------

def extract_study_context(record):

    text = record.get("evidence_text", "")

    context = {

        "evidence_id": record.get("evidence_id"),

        "passage_id": record.get("passage_id"),

        "pmid": record.get("pmid"),

        "title": record.get("title"),

        "publication_year": record.get(
            "publication_year"
        ),

        "evidence_text": text,

        "population": extract_population(text),

        "intervention": extract_intervention(text),

        "comparator": extract_comparator(text),

        "outcomes": extract_outcomes(text),

        "study_design": extract_study_design(text),

        "context_extraction_method": "rule_based",

    }

    return context


# --------------------------------------------------
# LOAD RECORDS
# --------------------------------------------------

def load_records():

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

                record = json.loads(line)

                validation = record.get(
                    "validation", {}
                )

                if validation.get("is_valid", False):
                    records.append(record)

            except json.JSONDecodeError as error:

                print(
                    f"Skipping invalid line {line_number}: "
                    f"{error}"
                )

    return records


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(results):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

def print_summary(results):

    print("\nSTUDY CONTEXT EXTRACTION SUMMARY")
    print("=" * 50)

    print(f"Total records: {len(results)}")

    fields = [
        "population",
        "intervention",
        "comparator",
        "outcomes",
        "study_design"
    ]

    for field in fields:

        extracted = sum(
            1 for result in results
            if result[field]
        )

        print(
            f"{field}: {extracted}/{len(results)}"
        )

    print(f"\nOutput: {OUTPUT_FILE}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading validated evidence...")

    records = load_records()

    print(f"Valid records: {len(records)}")

    print("\nExtracting study contexts...")

    results = [

        extract_study_context(record)

        for record in records

    ]

    save_results(results)

    print_summary(results)


if __name__ == "__main__":

    main()
