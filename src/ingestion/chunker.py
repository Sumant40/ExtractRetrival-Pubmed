import json
import re
from pathlib import Path


CHUNK_SIZE = 180
CHUNK_OVERLAP = 30


def split_into_sections(abstract):
    """
    Separate labelled abstract sections.
    """

    if not abstract:
        return []

    sections = []

    for line in abstract.splitlines():

        line = line.strip()

        if not line:
            continue

        match = re.match(
            r"^([A-Z][A-Z /-]{1,40}):\s*(.*)$",
            line
        )

        if match:
            section_name = match.group(1).strip()
            content = match.group(2).strip()

            if content:
                sections.append(
                    (section_name, content)
                )

        elif sections:
            previous_name, previous_text = sections[-1]

            sections[-1] = (
                previous_name,
                previous_text + " " + line
            )

        else:
            sections.append(
                ("ABSTRACT", line)
            )

    return sections


def create_chunks(text, chunk_size=CHUNK_SIZE,
                  overlap=CHUNK_OVERLAP):

    words = text.split()

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk_text = " ".join(words[start:end])

        chunks.append(chunk_text)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def process_articles(input_file, output_file):

    input_file = Path(input_file)
    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_articles = 0
    total_chunks = 0

    with input_file.open(
        "r", encoding="utf-8"
    ) as infile, output_file.open(
        "w", encoding="utf-8"
    ) as outfile:

        for line in infile:

            article = json.loads(line)

            total_articles += 1

            sections = split_into_sections(
                article.get("abstract")
            )

            section_number = 0

            for section_name, section_text in sections:

                section_chunks = create_chunks(
                    section_text
                )

                for chunk_number, chunk_text in enumerate(
                    section_chunks,
                    start=1
                ):

                    section_number += 1

                    passage = {
                        "passage_id": (
                            f"{article['pmid']}_"
                            f"{section_number:03d}"
                        ),

                        "pmid": article.get("pmid"),
                        "pmcid": article.get("pmcid"),
                        "title": article.get("title"),
                        "journal": article.get("journal"),
                        "publication_year": article.get(
                            "publication_year"
                        ),

                        "section": section_name,
                        "chunk_number": chunk_number,
                        "text": chunk_text,

                        "source": article.get("source"),
                        "doi": article.get("doi")
                    }

                    outfile.write(
                        json.dumps(
                            passage,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    total_chunks += 1

    print("Chunking completed.")
    print("Articles processed:", total_articles)
    print("Passages generated:", total_chunks)
    print("Output:", output_file)


if __name__ == "__main__":

    process_articles(
        "data/processed/pubmed_real_sample.jsonl",
        "data/processed/pubmed_passages.jsonl"
    )