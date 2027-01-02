"""Step 1: split papers into token-sized chunks and save them in SQLite."""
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
            for line in f:
                if line.strip():
                    yield json.loads(line)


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


def split(tok, text: str, size: int, overlap: int):
    """Yield exact slices of the text, each at most `size` tokens."""
    if not text:
        return
    spans = tok(text, add_special_tokens=False, return_offsets_mapping=True,
                verbose=False)["offset_mapping"]

    def word_start(i: int, floor: int) -> int:
        """Move left to a token that follows a space, if one is above floor."""
        j = i
        while j > floor and spans[j][0] == spans[j - 1][1]:
            j -= 1
        return j if j > floor else i

    start = 0
    while start < len(spans):
        end = min(start + size, len(spans))
        if end < len(spans):
            end = word_start(end, start + size // 2)
        yield text[spans[start][0]:spans[end - 1][1]]
        if end == len(spans):
            return
        start = word_start(end - overlap, start + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--model", default=MODEL, help="tokenizer to count with")
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--part", type=int, required=True, help="0 to parts-1")
    ap.add_argument("--tokens", type=int, default=448)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="papers, 0 = all")
    args = ap.parse_args()
    if not 0 <= args.part < args.parts:
        raise SystemExit("--part must be between 0 and parts-1")
    if not 0 <= args.overlap < args.tokens // 2:
        raise SystemExit("--overlap must be less than half of --tokens")

    tok = AutoTokenizer.from_pretrained(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"chunks_{args.part:02d}.db"
    if final.exists():
        raise SystemExit(f"{final} already exists; delete it to rebuild")
    tmp = final.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("CREATE TABLE chunks (row INTEGER PRIMARY KEY, paper_id TEXT, "
               "title TEXT, source TEXT, text TEXT)")
    seen, row, empty = set(), 0, 0
    db.execute("CREATE TABLE papers (paper_id TEXT PRIMARY KEY, meta TEXT)")
    for record in read_records(Path(args.input)):
        paper_id = next((str(record[k]) for k in ID_KEYS if record.get(k)), None)
        if paper_id is None:
            raise SystemExit(f"No ID field. Record keys: {list(record)}")
        # crc32 gives the same part on every run, unlike hash()
        if zlib.crc32(paper_id.encode()) % args.parts != args.part or paper_id in seen:
            continue
        seen.add(paper_id)
        title = flatten(record.get("title"))
        # the encoder reads title + chunk in 512 tokens, 3 of them special
        used = len(tok(title, add_special_tokens=False, verbose=False)["input_ids"])
        size = max(2 * args.overlap + 2, min(args.tokens, 509 - used))
        body = next((record[k] for k in BODY_KEYS if record.get(k)), "")
        pieces = [(source, piece)
                  for source, value in (("abstract", record.get("abstract")),
                                        ("body", body))
                  for piece in split(tok, flatten(value), size, args.overlap)]
        if not pieces:
            empty += 1
            if not title:
                continue
            pieces = [("title", title)]
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                       [(row + i, paper_id, title, s, t)
                        for i, (s, t) in enumerate(pieces)])
        # Insert paper metadata
        meta = {k: v for k, v in record.items() if k not in (*BODY_KEYS, "abstract")}
        db.execute("INSERT INTO papers VALUES (?, ?)",
        (paper_id, json.dumps(meta, ensure_ascii=False)))
        row += len(pieces)
        if len(seen) % 5_000 == 0:
            db.commit()
            print(f"{len(seen):,} papers, {row:,} chunks", flush=True)
        if args.limit and len(seen) >= args.limit:
            break
    db.execute("CREATE INDEX by_paper ON chunks (paper_id)")
    db.commit()
    db.close()
    if row == 0:
        raise SystemExit("No chunks produced: check the input field names")
    tmp.rename(final)
    print(f"Done: {len(seen):,} papers, {row:,} chunks ({row / len(seen):.1f} per "
          f"paper), {empty:,} without text, {final.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()