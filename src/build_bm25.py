"""Build one BM25 index over full papers, with the text stored inside it. CPU only."""
import argparse
import gzip
import json
import re
import shutil
import time
from pathlib import Path

import tantivy

ID_KEYS = ("pmcid", "pmid", "id", "doc_id")
BODY_KEYS = ("text", "body", "full_text", "body_text", "sections")
HEADING_KEYS = ("heading", "section", "title")
SKIP = re.compile(r"^\W*(\d+\W*)?(references|bibliography|acknowledge?ments?|funding|"
                  r"conflicts? of interest|competing interests?|author contributions?)"
                  r"\W*$", re.I)


def read_records(source: Path):
    files = [source] if source.is_file() else sorted(
        p for p in source.rglob("*") if p.name.endswith((".jsonl", ".jsonl.gz")))
    if not files:
        raise SystemExit(f"No .jsonl or .jsonl.gz files under {source}")
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"Bad JSON in {path} line {number}: {e}")


def flatten(value) -> str:
    """Join a string, list or dict of sections, leaving out reference-type sections."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n\n".join(filter(None, map(flatten, value)))
    if isinstance(value, dict):
        heading = next((value[k] for k in HEADING_KEYS
                        if isinstance(value.get(k), str)), "")
        if SKIP.match(heading):
            return ""
        if "text" in value:
            body = flatten(value["text"])
            return f"{heading}\n{body}".strip() if body else ""
        return "\n\n".join(filter(None, (
            "" if SKIP.match(str(k)) else flatten(v) for k, v in value.items())))
    return ""


def make_schema() -> tantivy.Schema:
    schema = tantivy.SchemaBuilder()
    schema.add_text_field("paper_id", stored=True, tokenizer_name="raw")
    schema.add_text_field("title", stored=True, tokenizer_name="en_stem")
    schema.add_text_field("text", stored=True, tokenizer_name="en_stem",
                          index_option="freq")
    schema.add_text_field("meta", stored=True, tokenizer_name="raw",
                          index_option="basic")
    return schema.build()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="/kaggle/working/bm25")
    ap.add_argument("--limit", type=int, default=0, help="papers, 0 = all")
    ap.add_argument("--total", type=int, default=500_000, help="for size estimate")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; delete it to rebuild")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    index = tantivy.Index(make_schema(), path=str(tmp))
    writer = index.writer(heap_size=1_000_000_000)

    seen, no_body, started = set(), 0, time.time()
    for record in read_records(Path(args.input)):
        paper_id = next((str(record[k]) for k in ID_KEYS if record.get(k)), None)
        if paper_id is None:
            raise SystemExit(f"No ID field. Record keys: {list(record)}")
        if paper_id in seen:
            continue
        title = flatten(record.get("title"))
        abstract = flatten(record.get("abstract"))
        body = flatten(next((record[k] for k in BODY_KEYS if record.get(k)), ""))
        if not (title or abstract or body):
            raise SystemExit(f"{paper_id} has no readable text. Keys: {list(record)}")
        if not seen:
            print("Fields in first record:", list(record))
        seen.add(paper_id)
        no_body += not body
        # every other field is kept, for writing references later
        meta = {k: v for k, v in record.items() if k not in (*BODY_KEYS, "abstract")}
        writer.add_document(tantivy.Document(
            paper_id=paper_id, title=title, text=f"{abstract}\n\n{body}".strip(),
            meta=json.dumps(meta, ensure_ascii=False)))
        if len(seen) % 20_000 == 0:
            writer.commit()
            print(f"{len(seen):,} papers", flush=True)
        if args.limit and len(seen) >= args.limit:
            break
    writer.commit()
    writer.wait_merging_threads()
    index.reload()
    count = index.searcher().num_docs
    if count != len(seen):
        raise SystemExit(f"Index has {count} papers, expected {len(seen)}")
    tmp.rename(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"DONE: {count:,} papers ({no_body:,} without body) in "
          f"{(time.time() - started) / 60:.1f} min, {size / 1e9:.2f} GB, about "
          f"{size / count * args.total / 1e9:.1f} GB for {args.total:,} papers")


if __name__ == "__main__":
    main()