
import json
import re

from pathlib import Path


INPUT_FILE = Path(
    "data/processed/pubmed_passages.jsonl"
)

OUTPUT_FILE = Path(
    "data/processed/evidence_records.jsonl"
)


def split_sentences(text):
    """
    Basic sentence segmentation for the initial prototype.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z])",
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def extract_evidence(passage):

    sentences = split_sentences(
        passage["text"]
    )

    evidence_records = []

    for index, sentence in enumerate(
        sentences,
        start=1
    ):

        record = {
            "evidence_id": (
                f"{passage['passage_id']}_"
                f"E{index:03d}"
            ),

            "passage_id": passage["passage_id"],

            "pmid": passage["pmid"],

            "pmcid": passage.get("pmcid"),

            "title": passage["title"],

            "section": passage["section"],

            "publication_year": passage.get(
                "publication_year"
            ),

            "evidence_text": sentence,

            "source": passage.get("source"),

            "doi": passage.get("doi")
        }

        evidence_records.append(record)

    return evidence_records


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_passages = 0
    total_evidence = 0

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as infile, OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as outfile:

        for line in infile:

            passage = json.loads(line)

            total_passages += 1

            records = extract_evidence(
                passage
            )

            for record in records:

                outfile.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_evidence += 1

    print("Evidence extraction completed.")
    print("Passages processed:", total_passages)
    print("Evidence records generated:", total_evidence)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
