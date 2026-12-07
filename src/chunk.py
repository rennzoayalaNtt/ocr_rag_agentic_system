"""data/ocr/**/*.json -> data/chunks/**/<doc>.jsonl  {id, source, page, text}"""
import json
import re

from config import DATA

MAX = 1200

for f in sorted((DATA / "ocr").rglob("*.json")):
    doc = json.loads(f.read_text(encoding="utf-8"))
    rows = []
    for page in doc["pages"]:
        text = re.sub(r"!\[\]\([^)]*\)", "", page["text"])
        buf = ""
        for block in [b.strip() for b in text.split("\n\n") if b.strip()]:
            # shortcut: a single block over MAX (e.g. a big table) stays whole, split it if retrieval gets noisy
            if buf and len(buf) + len(block) > MAX:
                rows.append((page["n"], buf))
                buf = ""
            buf = f"{buf}\n\n{block}" if buf else block
        if buf:
            rows.append((page["n"], buf))
    dest = DATA / "chunks" / f.relative_to(DATA / "ocr").with_suffix(".jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as out:
        for i, (n, t) in enumerate(rows):
            out.write(json.dumps({"id": f"{doc['source']}#{i}", "source": doc["source"], "page": n, "text": t}, ensure_ascii=False) + "\n")
    print(f"ok {doc['source']}: {len(rows)} chunks")
