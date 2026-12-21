
import json
from pathlib import Path
from lxml import etree


def get_text(element):
    """Extract text, including text inside nested XML tags."""
    if element is None:
        return None

    text = " ".join("".join(element.itertext()).split())
    return text if text else None


def extract_year(article):
    """Extract publication year from PubMed date fields."""
    pub_date = article.find(
        ".//Journal/JournalIssue/PubDate"
    )

    if pub_date is not None:
        year = pub_date.findtext("Year")
        if year:
            return year.strip()

        # Some records provide MedlineDate instead of Year.
        medline_date = pub_date.findtext("MedlineDate")
        if medline_date:
            return medline_date.strip()[:4]

    return None


def extract_authors(article):
    """Extract individual and collective author names."""
    authors = []

    author_list = article.find(".//AuthorList")
    if author_list is None:
        return authors

    for author in author_list.findall("Author"):
        collective = author.findtext("CollectiveName")

        if collective:
            authors.append(collective.strip())
            continue

        last = author.findtext("LastName")
        fore = author.findtext("ForeName")
        initials = author.findtext("Initials")

        name = " ".join(
            part.strip()
            for part in [fore or initials, last]
            if part
        )

        if name:
            authors.append(name)

    return authors


def extract_abstract(article):
    """Extract abstract sections and their labels."""
    abstract = article.find(".//Abstract")

    if abstract is None:
        return None

    sections = []

    for item in abstract.findall("AbstractText"):
        label = item.get("Label") or item.get("NlmCategory")
        content = get_text(item)

        if content:
            if label:
                sections.append(f"{label}: {content}")
            else:
                sections.append(content)

    return "\n".join(sections) if sections else None


def extract_doi(pubmed_article):
    """Extract DOI from PubMed article identifiers."""
    for article_id in pubmed_article.findall(
        ".//PubmedData/ArticleIdList/ArticleId"
    ):
        if article_id.get("IdType") == "doi":
            return get_text(article_id)

    return None


def parse_pubmed_xml(xml_path):
    """Read PubMed XML and yield one structured record at a time."""

    context = etree.iterparse(
        str(xml_path),
        events=("end",),
        tag="PubmedArticle"
    )

    for _, pubmed_article in context:
        citation = pubmed_article.find("MedlineCitation")
        article = citation.find("Article") if citation is not None else None

        if citation is None or article is None:
            pubmed_article.clear()
            continue

        pmid = get_text(citation.find("PMID"))

        record = {
            "pmid": pmid,
            "pmcid": None,
            "title": get_text(article.find("ArticleTitle")),
            "authors": extract_authors(article),
            "journal": get_text(
                article.find(".//Journal/Title")
            ),
            "publication_year": extract_year(article),
            "abstract": extract_abstract(article),
            "doi": extract_doi(pubmed_article),
            "source": "PubMed"
        }

        yield record

        # Release processed XML elements to control memory use.
        pubmed_article.clear()
        while pubmed_article.getprevious() is not None:
            del pubmed_article.getparent()[0]


def save_jsonl(records, output_path):
    """Save structured records as JSON Lines."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            count += 1

    print(f"Saved {count} records to {output_path}")


if __name__ == "__main__":
    input_file = Path("data/sample/pubmed_real_sample.xml")
    output_file = Path("data/processed/pubmed_real_sample.jsonl")

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input XML not found: {input_file}"
        )

    records = parse_pubmed_xml(input_file)
    save_jsonl(records, output_file)
