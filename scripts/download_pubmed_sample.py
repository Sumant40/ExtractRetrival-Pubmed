from Bio import Entrez
from pathlib import Path
import os
import time

# NCBI identification
Entrez.email = os.getenv("NCBI_EMAIL")

if not Entrez.email:
    raise ValueError(
        "Set your NCBI_EMAIL environment variable first."
    )

Entrez.tool = "SPARK_Task2"

# Search configuration
SEARCH_QUERY = (
    '"chronic lymphocytic leukemia"[Title/Abstract] '
    'AND (ibrutinib OR resistance)'
)

MAX_RECORDS = 20

OUTPUT_FILE = Path(
    "data/sample/pubmed_real_sample.xml"
)


def download_pubmed_records():

    print("Searching PubMed...")

    # Step 1: Search PubMed
    with Entrez.esearch(
        db="pubmed",
        term=SEARCH_QUERY,
        retmax=MAX_RECORDS,
        sort="relevance"
    ) as handle:

        search_results = Entrez.read(handle)

    pmids = search_results["IdList"]

    print("Total matching records:",
          search_results["Count"])

    print("PMIDs retrieved:", len(pmids))

    if not pmids:
        print("No records found.")
        return

    print("\nDownloading PubMed XML...")

    # Step 2: Fetch complete records
    with Entrez.efetch(
        db="pubmed",
        id=pmids,
        rettype="xml",
        retmode="xml"
    ) as handle:

        xml_data = handle.read()

    # Step 3: Save raw XML
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_bytes(xml_data)

    print("\nDownload completed.")
    print("Records downloaded:", len(pmids))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    download_pubmed_records()