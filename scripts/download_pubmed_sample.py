import argparse, json, random, shutil, time, urllib.parse, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from lxml import etree

EMAIL = "sumantjadiyappagoudar@gmail.com"   # set this: NCBI asks for a contact address
ROOT = Path("/kaggle")
BUCKET = "pmc-oa-opendata"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
SHARD, PROCS, THREADS = 10_000, 4, 16
LABELS = {
    "introduction": ("intro", "background"),
    "methods": ("method", "materials and"),
    "results": ("result", "findings"),
    "discussion": ("discussion",),
    "conclusion": ("conclu",),
}
XLINK = "{http://www.w3.org/1999/xlink}href"
s3 = None

def init():
    global s3
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(
        signature_version=UNSIGNED, max_pool_connections=THREADS,
        retries={"max_attempts": 10, "mode": "adaptive"}))

def xml_root(data):
    return etree.fromstring(data, etree.XMLParser(huge_tree=True))

def text_of(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""

def label(sec_type, title):
    key = f"{sec_type} {title}".lower()
    return next((n for n, kws in LABELS.items() if any(k in key for k in kws)), "other")

def paragraphs(el):
    # outermost <p> only, so nested ones aren't duplicated
    found = [text_of(p) for p in el.iter("p") if next(p.iterancestors("p"), None) is None]
    return [p for p in found if p]

def heading(el):
    return " ".join(filter(None, (text_of(el.find("label")), text_of(el.find("caption")))))

def floats(root):
    """One entry per table and per figure caption."""
    for wrap in root.iter("table-wrap"):
        rows = [" | ".join(text_of(c) for c in tr if c.tag in ("th", "td"))
                for tr in wrap.iter("tr")]
        rows.append(text_of(wrap.find("table-wrap-foot")))
        text = "\n".join(filter(None, [heading(wrap), *rows]))
        if text:
            yield {"section": "table", "title": heading(wrap), "text": text}
    for fig in root.iter("fig"):
        if heading(fig):
            yield {"section": "figure", "title": text_of(fig.find("label")), "text": heading(fig)}

def parse(data, pmcid, version):
    root = xml_root(data)
    for el in root.iter("{*}*"):  # drop any XML namespaces
        el.tag = etree.QName(el).localname
    meta = root.find("front/article-meta")
    if meta is None:
        raise ValueError("no article-meta")
    etree.strip_elements(root, "sub-article", "tex-math", with_tail=False)
    float_parts = list(floats(root))
    etree.strip_elements(root, "table-wrap", "fig", with_tail=False)

    ids = {e.get("pub-id-type"): e.text for e in meta.findall("article-id")}
    lic = meta.find("permissions/license")
    base = {
        "pmcid": pmcid, "version": version,
        "pmid": ids.get("pmid"), "doi": ids.get("doi"),
        "title": text_of(meta.find("title-group/article-title")),
        "journal": text_of(root.find("front/journal-meta//journal-title")),
        "year": meta.findtext("pub-date/year"),
        "license": meta.findtext("permissions//license_ref")
                   or (lic.get(XLINK) if lic is not None else None),
    }
    sections = [("abstract", "Abstract", paragraphs(a)) for a in meta.findall("abstract")]
    body = root.find("body")
    if body is not None:
        found = []
        for el in body.iterchildren(tag=etree.Element):
            title = text_of(el.find("title"))
            found.append((label(el.get("sec-type", ""), title), title, paragraphs(el)))
        if not any(p for _, _, p in found):  # scanned article: OCR text only
            found = [("ocr", "OCR text", [text_of(x)]) for x in body.iter("preformat")]
        sections += found

    record = [{"section": s, "title": t, "text": "\n".join(p)} for s, t, p in sections if p]
    return {**base, "sections": record + float_parts}

def fetch(pmcid):
    try:
        resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{pmcid}.", Delimiter="/")
        versions = [p["Prefix"].rstrip("/") for p in resp.get("CommonPrefixes", [])]
        if not versions:
            return pmcid, None, "missing"
        v = max(versions, key=lambda x: int(x.rsplit(".", 1)[1]))
        data = s3.get_object(Bucket=BUCKET, Key=f"{v}/{v}.xml")["Body"].read()
        return pmcid, parse(data, pmcid, v), None
    except Exception as e:
        return pmcid, None, repr(e)

def efetch(wanted):
    """Fallback for articles S3 couldn't give us. Yields (pmcid, record)."""
    query = urllib.parse.urlencode({"db": "pmc", "id": ",".join(x[3:] for x in wanted),
                                    "tool": "spark_corpus", "email": EMAIL}).encode()
    for attempt in range(4):
        try:
            time.sleep(2 + 5 * attempt)  # 4 processes together stay under 3 requests/s
            root = xml_root(urllib.request.urlopen(EFETCH, data=query, timeout=180).read())
            break
        except Exception as e:
            print("efetch retry:", e, flush=True)
    else:
        return
    for art in root.iter("{*}article"):
        for e in art.findall("{*}front/{*}article-meta/{*}article-id"):
            if e.get("pub-id-type") in ("pmc", "pmcid"):
                pmcid = "PMC" + e.text.removeprefix("PMC")
                if pmcid in wanted:
                    try:
                        yield pmcid, parse(etree.tostring(art, with_tail=False), pmcid, "efetch")
                    except Exception as err:
                        print(pmcid, repr(err), flush=True)
                break

def run_shard(n, ids, out, deadline):
    if time.time() > deadline:
        return None
    name = f"part-{n:05d}"
    tmp, path = out / f"{name}.tmp", out / f"{name}.zip"
    docs = raw = 0
    left = {}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, \
            z.open(f"{name}.jsonl", "w", force_zip64=True) as f:
        def write(record):
            nonlocal docs, raw
            line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
            f.write(line)
            docs += 1
            raw += len(line)

        with ThreadPoolExecutor(THREADS) as pool:
            for pmcid, record, err in pool.map(fetch, ids):
                if err:
                    left[pmcid] = err
                else:
                    write(record)

        errors = [e for e in left.values() if e != "missing"]
        # don't mark a shard done if something is badly wrong (e.g. Internet off)
        if len(errors) > 0.05 * len(ids):
            raise RuntimeError(f"{name}: {len(errors)} errors, e.g. {errors[0]}")

        pending = sorted(left)
        for i in range(0, len(pending), 50):
            for pmcid, record in efetch(set(pending[i:i + 50])):
                if left.pop(pmcid, None) is not None:
                    write(record)
    tmp.rename(path)
    (out / f"failed-{n:05d}.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in left.items()))
    return n, docs, raw, path.stat().st_size, len(left)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--hours", type=float, default=11)
    args = ap.parse_args(argv)

    id_file = next((ROOT / "input").rglob("Challenge_PMCIDs*.txt"))
    ids = [l.strip() for l in open(id_file, encoding="utf-8-sig") if l.strip()]
    total, size = len(ids), SHARD
    out = ROOT / "working"
    if args.sample:
        ids = random.Random(0).sample(ids, args.sample)
        size = -(-args.sample // PROCS)
        out = ROOT / "temp" / "sample"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.tmp"):
        old.unlink()
    if not args.sample:  # carry over shards from an earlier run of THIS script
        for p in (ROOT / "input").rglob("part-*.zip"):
            if not (out / p.name).exists():
                shutil.copy(p, out / p.name)
                log = p.with_name(p.stem.replace("part", "failed") + ".tsv")
                if log.exists():
                    shutil.copy(log, out / log.name)

    shards = [ids[i:i + size] for i in range(0, len(ids), size)]
    todo = [(n, s) for n, s in enumerate(shards)
            if args.sample or not (out / f"part-{n:05d}.zip").exists()]
    start, stats = time.time(), []
    with ProcessPoolExecutor(PROCS, initializer=init) as ex:
        futures = [ex.submit(run_shard, n, s, out, start + args.hours * 3600) for n, s in todo]
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except Exception as e:
                print("FAILED:", e, flush=True)
                continue
            if r:
                stats.append(r)
                print(f"shard {r[0]}: articles={r[1]} failed={r[4]} "
                      f"elapsed={(time.time() - start) / 60:.1f} min", flush=True)

    print(f"{len(list(out.glob('part-*.zip')))}/{len(shards)} shards present")
    if args.sample and len(stats) == len(shards):
        k = total / args.sample
        print(f"PROJECTED: raw={sum(r[2] for r in stats) * k / 1e9:.1f} GB  "
              f"zipped={sum(r[3] for r in stats) * k / 1e9:.1f} GB  "
              f"time={(time.time() - start) * k / 3600:.1f} h")

if __name__ == "__main__":
    main()
