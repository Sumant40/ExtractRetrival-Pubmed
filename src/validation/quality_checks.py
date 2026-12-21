
import json
from pathlib import Path


def validate_jsonl(file_path):
    total = 0
    missing_pmid = 0
    missing_title = 0
    missing_abstract = 0
    pmids = set()
    duplicates = 0

    with Path(file_path).open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:
            record = json.loads(line)
            total += 1

            if not record.get("pmid"):
                missing_pmid += 1
            elif record["pmid"] in pmids:
                duplicates += 1
            else:
                pmids.add(record["pmid"])

            if not record.get("title"):
                missing_title += 1

            if not record.get("abstract"):
                missing_abstract += 1

    print("Total records:", total)
    print("Missing PMID:", missing_pmid)
    print("Duplicate PMID:", duplicates)
    print("Missing title:", missing_title)
    print("Missing abstract:", missing_abstract)


if __name__ == "__main__":
    validate_jsonl(
        "data/processed/pubmed_real_sample.jsonl"
    )
