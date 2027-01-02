
import argparse
import gzip
import json
import re
import sqlite3
import zlib
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "ncbi/MedCPT-Article-Encoder"

ID_KEYS = ("pmcid", "pmid", "id", "doc_id")

BODY_KEYS = (
    "text", "body", "full_text", "body_text", "sections"
)

HEADING_KEYS = ("heading", "section", "title")

SKIP = re.compile(
    r"^\W*(\d+\W*)?(references|bibliography|"
    r"acknowledge?ments?|funding|conflicts? of interest|"
    r"competing interests?|author contributions?)\W*$",
    re.I
)

# Only retain useful metadata.
METADATA_KEYS = {
    "pmcid", "pmid", "id", "doc_id",
    "title", "authors", "author", "journal",
    "year", "publication_date", "doi",
    "keywords", "mesh_terms", "source"
}


def read_records(source: Path):

    files = (
        [source]
        if source.is_file()
        else sorted(
            p for p in source.rglob("*")
            if p.name.endswith((".jsonl", ".jsonl.gz"))
        )
    )

    if not files:
        raise SystemExit(f"No JSONL files found: {source}")

    for path in files:

        opener = gzip.open if path.suffix == ".gz" else open

        with opener(path, "rt", encoding="utf-8") as f:

            for line in f:
                if line.strip():
                    yield json.loads(line)


def flatten(value):

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        return "\n\n".join(
            filter(None, map(flatten, value))
        )

    if isinstance(value, dict):

        heading = next(
            (
                value[k]
                for k in HEADING_KEYS
                if isinstance(value.get(k), str)
            ),
            ""
        )

        if SKIP.match(heading):
            return ""

        if "text" in value:

            body = flatten(value["text"])

            return f"{heading}\n{body}".strip() if body else ""

        return "\n\n".join(
            filter(
                None,
                (
                    "" if SKIP.match(str(k)) else flatten(v)
                    for k, v in value.items()
                )
            )
        )

    return ""


def split(tok, text, size, overlap):

    if not text:
        return

    spans = tok(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False
    )["offset_mapping"]

    start = 0

    while start < len(spans):

        end = min(start + size, len(spans))

        if end < len(spans):

            floor = start + size // 2

            j = end

            while (
                j > floor
                and spans[j][0] == spans[j - 1][1]
            ):
                j -= 1

            if j > floor:
                end = j

        chunk = text[
            spans[start][0]:
            spans[end - 1][1]
        ]

        if chunk.strip():
            yield chunk

        if end == len(spans):
            break

        next_start = max(start + 1, end - overlap)

        start = next_start


def create_database(path):

    db = sqlite3.connect(path)

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA cache_size=-65536")

    db.execute("""
        CREATE TABLE papers (
            paper_id TEXT PRIMARY KEY,
            meta TEXT
        )
    """)

    db.execute("""
        CREATE TABLE chunks (
            row INTEGER PRIMARY KEY,
            paper_id TEXT NOT NULL,
            source TEXT NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id)
        )
    """)

    return db


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="chunks")

    ap.add_argument("--model", default=MODEL)

    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--part", type=int, required=True)

    ap.add_argument("--tokens", type=int, default=448)
    ap.add_argument("--overlap", type=int, default=32)

    ap.add_argument("--limit", type=int, default=0)

    ap.add_argument("--batch", type=int, default=500)

    args = ap.parse_args()

    if not 0 <= args.part < args.parts:
        raise SystemExit("Invalid partition number")

    if not 0 <= args.overlap < args.tokens // 2:
        raise SystemExit("Invalid overlap")

    if args.batch < 1:
        raise SystemExit("Batch must be positive")

    print("Loading tokenizer...")

    tok = AutoTokenizer.from_pretrained(args.model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    final = out / f"chunks_{args.part:02d}.db"
    tmp = out / f"chunks_{args.part:02d}.tmp.db"

    if final.exists():
        raise SystemExit(
            f"{final} already exists. Remove it before rebuilding."
        )

    if tmp.exists():
        tmp.unlink()

    db = create_database(tmp)

    seen = set()

    row = 0
    empty = 0
    processed = 0

    chunk_batch = []

    try:

        for record in read_records(Path(args.input)):

            paper_id = next(
                (
                    str(record[k])
                    for k in ID_KEYS
                    if record.get(k)
                ),
                None
            )

            if paper_id is None:
                continue

            # Deterministic partitioning.
            if zlib.crc32(
                paper_id.encode("utf-8")
            ) % args.parts != args.part:
                continue

            if paper_id in seen:
                continue

            seen.add(paper_id)
            processed += 1

            title = flatten(record.get("title"))

            title_tokens = len(
                tok(
                    title,
                    add_special_tokens=False
                )["input_ids"]
            )

            size = max(
                2 * args.overlap + 2,
                min(args.tokens, 509 - title_tokens)
            )

            body = next(
                (
                    record[k]
                    for k in BODY_KEYS
                    if record.get(k)
                ),
                ""
            )

            pieces = []

            for source, value in (
                ("abstract", record.get("abstract")),
                ("body", body)
            ):

                content = flatten(value)

                for piece in split(
                    tok,
                    content,
                    size,
                    args.overlap
                ):

                    pieces.append((source, piece))

            if not pieces:

                empty += 1

                if title:
                    pieces.append(("title", title))
                else:
                    continue

            # Store metadata once per paper.
            metadata = {
                k: record[k]
                for k in METADATA_KEYS
                if k in record
            }

            # Never store document body in metadata.
            metadata_json = json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(",", ":")
            )

            db.execute(
                "INSERT INTO papers VALUES (?, ?)",
                (paper_id, metadata_json)
            )

            for source, piece in pieces:

                chunk_batch.append(
                    (row, paper_id, source, piece)
                )

                row += 1

            if processed % args.batch == 0:

                db.executemany(
                    """
                    INSERT INTO chunks
                    (row, paper_id, source, text)
                    VALUES (?, ?, ?, ?)
                    """,
                    chunk_batch
                )

                chunk_batch.clear()

                db.commit()

                print(
                    f"Papers: {processed:,} | "
                    f"Chunks: {row:,} | "
                    f"Empty: {empty:,}",
                    flush=True
                )

            if args.limit and processed >= args.limit:
                break

        # Insert remaining chunks.
        if chunk_batch:

            db.executemany(
                """
                INSERT INTO chunks
                (row, paper_id, source, text)
                VALUES (?, ?, ?, ?)
                """,
                chunk_batch
            )

            db.commit()

        print("Creating indexes...")

        db.execute(
            "CREATE INDEX by_paper ON chunks(paper_id)"
        )

        db.execute(
            "CREATE INDEX by_source ON chunks(source)"
        )

        db.commit()

        db.execute("PRAGMA optimize")

        db.close()

        # Rename only after successful processing.
        tmp.rename(final)

        size_gb = final.stat().st_size / 1e9

        print("\n========== COMPLETE ==========")

        print(f"Papers: {processed:,}")
        print(f"Chunks: {row:,}")
        print(f"Average chunks/paper: {row / max(processed, 1):.2f}")
        print(f"Empty papers: {empty:,}")
        print(f"Database: {final}")
        print(f"Database size: {size_gb:.2f} GB")

    except Exception:

        db.close()
        raise


if __name__ == "__main__":
    main()
