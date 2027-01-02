"""Expand the question, search BM25, rerank passages, extract and check quotes."""
import argparse
import json
import re
from pathlib import Path

import tantivy
import torch
from pydantic import BaseModel, ValidationError
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANKER = "ncbi/MedCPT-Cross-Encoder"
STOP = set("a an and are as at be been by do does for from how in is it of on or "
           "that the their there these this to was were what which who with".split())

EXPAND = """Write search queries for a keyword search over biomedical papers.
Cover each idea in the question. Add synonyms, drug aliases, gene symbols and
abbreviations. Add one query that would find evidence against the expected answer.
Reply with JSON only: {{"queries": ["..."]}}

Question: {question}"""

EXTRACT = """Answer the question using only these passages. List each claim with a
quote copied exactly from one passage, and that passage's id.
Reply with JSON only: {{"claims": [{{"claim": "...", "quote": "...", "source": "S1"}}]}}

Question: {question}

{passages}"""


class Queries(BaseModel):
    queries: list[str]


class Claim(BaseModel):
    claim: str
    quote: str
    source: str


class Claims(BaseModel):
    claims: list[Claim]


def ask(llm, prompt: str, schema: type[BaseModel]):
    """Return a parsed reply, or None after a retry with more tokens."""
    for max_tokens in (2048, 4096):
        text = llm.chat(prompt, max_new_tokens=max_tokens)
        try:
            return schema.model_validate_json(text[text.find("{"): text.rfind("}") + 1])
        except ValidationError:
            continue
    return None


def search(index, queries: list[str], top: int) -> list[dict]:
    """Run every query and merge the rankings by reciprocal rank fusion."""
    searcher = index.searcher()
    scores, addresses = {}, {}
    for query in queries:
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOP]
        if not words:
            continue
        parsed = index.parse_query(" ".join(words), ["title", "text"],
                                   field_boosts={"title": 2.0})
        for rank, (_, address) in enumerate(searcher.search(parsed, top).hits, 1):
            paper_id = searcher.doc(address)["paper_id"][0]
            scores[paper_id] = scores.get(paper_id, 0.0) + 1 / (60 + rank)
            addresses[paper_id] = address
    papers = []
    for paper_id in sorted(scores, key=lambda p: (-scores[p], p))[:top]:
        doc = searcher.doc(addresses[paper_id])
        papers.append({"paper_id": paper_id, "title": doc["title"][0],
                       "text": doc["text"][0], "meta": json.loads(doc["meta"][0])})
    return papers


def split(text: str, size: int = 220, overlap: int = 40) -> list[str]:
    """Exact slices of the text, so quotes can be checked against them."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    pieces = []
    for start in range(0, len(words), size - overlap):
        end = min(start + size, len(words))
        pieces.append(text[words[start][0]:words[end - 1][1]])
        if end == len(words):
            break
    return pieces


class Reranker:
    def __init__(self, model_dir: str):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model = model.to(self.device).eval()
        if self.device != "cpu":
            self.model.half()

    @torch.inference_mode()
    def best(self, question: str, papers: list[dict], top: int,
             per_paper: int = 2, batch: int = 64) -> list[dict]:
        passages = [{**p, "passage": piece} for p in papers
                    for piece in (split(p["text"]) or [p["title"]])]
        scores = []
        for i in range(0, len(passages), batch):
            group = passages[i:i + batch]
            enc = self.tok([question] * len(group),
                           [f"{p['title']}. {p['passage']}" for p in group],
                           truncation="only_second", padding=True, max_length=512,
                           return_tensors="pt").to(self.device)
            scores += self.model(**enc).logits.squeeze(-1).float().cpu().tolist()
        chosen, used = [], {}
        for i in sorted(range(len(passages)), key=lambda i: -scores[i]):
            paper_id = passages[i]["paper_id"]
            if used.get(paper_id, 0) < per_paper:
                used[paper_id] = used.get(paper_id, 0) + 1
                chosen.append(passages[i])
            if len(chosen) == top:
                break
        return chosen


def squash(text: str) -> str:
    return " ".join(text.split())


def answer(llm, reranker, index, question: str, papers: int = 50, top: int = 8) -> dict:
    result = {"question": question, "answer": "", "references": [], "error": None}
    expanded = ask(llm, EXPAND.format(question=question), Queries)
    queries = [question] + (expanded.queries[:6] if expanded else [])
    found = search(index, queries, papers)
    result["queries"] = queries
    result["retrieved"] = [p["paper_id"] for p in found]
    if not found:
        return result
    passages = {f"S{i}": p for i, p in enumerate(reranker.best(question, found, top), 1)}
    shown = "\n\n".join(f"[{k}] {p['title']}\n{p['passage']}"
                        for k, p in passages.items())
    reply = ask(llm, EXTRACT.format(question=question, passages=shown), Claims)
    if reply is None:
        result["error"] = "no valid JSON from the model"
        return result
    refs, sentences = [], []
    for c in reply.claims:
        source = passages.get(c.source.strip("[]"))
        quote = squash(c.quote)
        # drop claims whose quote is too short to mean anything, or not in the passage
        if not source or len(quote) < 20 or quote not in squash(source["passage"]):
            continue
        ids = [r["paper_id"] for r in refs]
        if source["paper_id"] not in ids:
            refs.append({"paper_id": source["paper_id"], "title": source["title"],
                         "meta": source["meta"], "quotes": []})
            ids.append(source["paper_id"])
        number = ids.index(source["paper_id"]) + 1
        refs[number - 1]["quotes"].append(c.quote)
        sentences.append(f"{c.claim.strip()} [{number}]")
    result["answer"] = " ".join(sentences)
    result["references"] = refs
    result["claims_dropped"] = len(reply.claims) - len(sentences)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--question")
    ap.add_argument("--questions", help="text file, one question per line")
    ap.add_argument("--llm", default="/tmp/gpt-oss-20b")
    ap.add_argument("--reranker", default=RERANKER)
    ap.add_argument("--out", default="/kaggle/working/answers.jsonl")
    args = ap.parse_args()
    if bool(args.question) == bool(args.questions):
        raise SystemExit("Give exactly one of --question or --questions")
    questions = [args.question] if args.question else [
        q.strip() for q in Path(args.questions).read_text("utf-8").splitlines()
        if q.strip()]

    from spark_task2.llm import LLM
    index = tantivy.Index.open(args.index)
    reranker = Reranker(args.reranker)  # loaded first so the LLM fits around it
    llm = LLM(args.llm)
    with open(args.out, "w", encoding="utf-8") as f:
        for question in questions:
            result = answer(llm, reranker, index, question)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            print(question, "\n", result["answer"] or result["error"] or "No answer")


if __name__ == "__main__":
    main()