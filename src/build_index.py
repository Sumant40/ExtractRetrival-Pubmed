"""Chunk papers, embed the chunks on all GPUs, build FAISS and BM25 indexes."""
import argparse
import gzip
import json
import shutil
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
import tantivy
import torch
import torch.multiprocessing as mp
from transformers import AutoModel, AutoTokenizer

MODEL = "ncbi/MedCPT-Article-Encoder"
SHARD = 20_000  # chunks per vector file; a stopped run resumes at this grain
ID_KEYS = ("pmcid", "pmid", "id", "doc_id")
BODY_KEYS = ("text", "body", "full_text", "body_text", "sections")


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
    """Body text may be a string, a list of sections, or a dict of sections."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(flatten(v) for v in value)
    if isinstance(value, dict):
        if "text" in value:
            return flatten(value["text"])
        return " ".join(flatten(v) for v in value.values())
    return ""


def chunk(text: str, size: int, overlap: int):
    words = text.split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def build_chunks(args, db_path: Path) -> None:
    if db_path.exists():
        print("chunks.db exists, skipping chunking")
        return
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("CREATE TABLE chunks (row INTEGER PRIMARY KEY, paper_id TEXT, "
               "title TEXT, text TEXT)")
    seen, row, empty = set(), 0, 0
    for record in read_records(Path(args.input)):
        paper_id = next((str(record[k]) for k in ID_KEYS if record.get(k)), None)
        if paper_id is None:
            raise SystemExit(f"No ID field. Record keys: {list(record)}")
        if paper_id in seen:
            continue
        seen.add(paper_id)
        title = flatten(record.get("title"))
        # abstract and body are chunked apart, so the abstract stays whole
        parts = [flatten(record.get("abstract"))]
        parts.append(next((flatten(record[k]) for k in BODY_KEYS if record.get(k)), ""))
        pieces = [c for part in parts for c in chunk(part, args.words, args.overlap)]
        if not pieces:
            empty += 1
            if not title:
                continue
            pieces = [title]
        if args.max_chunks:
            pieces = pieces[:args.max_chunks]
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                       [(row + i, paper_id, title, p) for i, p in enumerate(pieces)])
        row += len(pieces)
        if len(seen) % 10_000 == 0:
            db.commit()
            print(f"{len(seen):,} papers, {row:,} chunks", flush=True)
        if args.limit and len(seen) >= args.limit:
            break
    db.commit()
    db.close()
    if row == 0:
        raise SystemExit("No chunks produced: check the input field names")
    tmp.rename(db_path)
    print(f"{len(seen):,} papers, {row:,} chunks, {empty:,} without abstract or body")


def count(db_path: Path) -> int:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def embed_worker(rank: int, workers: int, args, out: Path, total: int) -> None:
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    if device != "cpu":
        model = model.half()  # T4 has no bfloat16
    db = sqlite3.connect(out / "chunks.db")
    for shard in range(rank, (total + SHARD - 1) // SHARD, workers):
        target = out / "vectors" / f"{shard:06d}.npy"
        if target.exists():
            continue
        started = time.time()
        rows = db.execute(
            "SELECT title, text FROM chunks WHERE row >= ? AND row < ? ORDER BY row",
            (shard * SHARD, (shard + 1) * SHARD)).fetchall()
        # batch similar lengths together to waste less padding
        order = sorted(range(len(rows)), key=lambda i: len(rows[i][1]))
        vectors = None
        for start in range(0, len(order), args.batch):
            ids = order[start:start + args.batch]
            enc = tok([rows[i][0] for i in ids], [rows[i][1] for i in ids],
                      truncation=True, padding=True, max_length=512,
                      return_tensors="pt").to(device)
            with torch.inference_mode():
                cls = model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
            if vectors is None:
                vectors = np.empty((len(rows), cls.shape[1]), dtype="float16")
            vectors[ids] = cls
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, vectors)
        tmp.rename(target)  # a half-written shard never looks finished
        print(f"[{device}] shard {shard}: {len(rows) / (time.time() - started):.0f} "
              "chunks/s", flush=True)


def build_faiss(out: Path, total: int) -> None:
    files = sorted((out / "vectors").glob("*.npy"))
    sample = np.concatenate([
        np.load(f, mmap_mode="r")[::max(1, total // 100_000)].astype("float32")
        for f in files])
    # 1 byte per dimension, inner product (what MedCPT is trained for)
    index = faiss.IndexScalarQuantizer(
        sample.shape[1], faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    index.train(sample)
    for f in files:  # file order equals row order, so vector position == row
        index.add(np.load(f).astype("float32"))
    if index.ntotal != total:
        raise SystemExit(f"{index.ntotal} vectors for {total} chunks")
    faiss.write_index(index, str(out / "dense.faiss"))
    print(f"FAISS: {index.ntotal:,} vectors")


def build_bm25(out: Path) -> None:
    folder = out / "bm25"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    schema = tantivy.SchemaBuilder()
    schema.add_integer_field("row", stored=True)
    schema.add_text_field("text", tokenizer_name="en_stem")
    index = tantivy.Index(schema.build(), path=str(folder))
    writer = index.writer()
    with sqlite3.connect(out / "chunks.db") as db:
        for row, title, text in db.execute("SELECT row, title, text FROM chunks"):
            writer.add_document(tantivy.Document(row=row, text=f"{title} {text}"))
    writer.commit()
    writer.wait_merging_threads()
    print("BM25 index written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL file or folder")
    ap.add_argument("--out", default="/kaggle/working/index")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--words", type=int, default=220)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="papers, 0 = all")
    ap.add_argument("--max-chunks", type=int, default=0, help="per paper, 0 = all")
    args = ap.parse_args()
    if not 0 <= args.overlap < args.words:
        raise SystemExit("--overlap must be smaller than --words")

    out = Path(args.out)
    (out / "vectors").mkdir(parents=True, exist_ok=True)
    # resuming with different settings would mix up rows and vectors
    config = {k: getattr(args, k) for k in
              ("input", "model", "words", "overlap", "limit", "max_chunks")}
    config_file = out / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise SystemExit(f"{out} was built with other settings; use a new --out")
    config_file.write_text(json.dumps(config))

    build_chunks(args, out / "chunks.db")
    total = count(out / "chunks.db")
    print(f"{total:,} chunks; dense index will be about {total * 768 / 1e9:.2f} GB")

    # download once, so the GPU processes do not race for the same files
    AutoTokenizer.from_pretrained(args.model)
    AutoModel.from_pretrained(args.model)
    workers = max(1, torch.cuda.device_count())
    print(f"Embedding with {workers} process(es)")
    mp.spawn(embed_worker, args=(workers, args, out, total), nprocs=workers)

    build_faiss(out, total)
    build_bm25(out)
    used = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Done. {out} uses {used / 1e9:.2f} GB")


if __name__ == "__main__":
    main()