"""OCR stage: data/raw/** -> data/ocr/**/<doc>.json  {source, pages: [{n, text}]}

py src/ocr.py                       # OCRia-nano-1 -> data/ocr
py src/ocr.py --backend tesseract --out data/ocr-tesseract   # pilot comparison
"""
import argparse
import json
import time
from pathlib import Path

from config import DATA  # also sets LITEPARSE_MODEL_DIR
from liteparse import LiteParse

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, default=DATA / "raw")
ap.add_argument("--out", type=Path, default=DATA / "ocr")
ap.add_argument("--backend", default="ocria-nano")
ap.add_argument("--force", action="store_true", help="redo OCR even if the output is newer than the source")
args = ap.parse_args()

parser = LiteParse(ocr_backend=args.backend, output_format="markdown", quiet=True)
files = [p for p in sorted(args.raw.rglob("*")) if p.suffix.lower() in EXTS]
total_pages, total_s = 0, 0.0

for f in files:
    rel = f.relative_to(args.raw)
    dest = args.out / rel.parent / (f.name + ".json")
    if not args.force and dest.exists() and dest.stat().st_mtime >= f.stat().st_mtime:
        print(f"skip {rel} (already done)")
        continue
    t = time.perf_counter()
    try:
        res = parser.parse(str(f))
    except Exception as e:
        print(f"FAIL {rel}: {e}")
        continue
    dt = time.perf_counter() - t
    pages = [{"n": p.page_num, "text": p.markdown or p.text} for p in res.pages]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"source": rel.as_posix(), "pages": pages}, ensure_ascii=False), encoding="utf-8")
    total_pages += len(pages)
    total_s += dt
    print(f"ok {rel}: {len(pages)} pages, {dt / max(len(pages), 1) * 1000:.0f} ms/page")

print(f"{len(files)} files, {total_pages} pages, {total_s:.1f}s [{args.backend}]")
