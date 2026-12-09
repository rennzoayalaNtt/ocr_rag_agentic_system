"""Embeddable OCR + RAG pipeline: parse, chunk, embed (ONNX), SQLite store, ingest, query."""
from __future__ import annotations

import os
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import numpy as np

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".txt", ".md"}
TEXT_EXTS = {".txt", ".md"}


def _tok(text: str) -> list[str]:
    norm = unicodedata.normalize("NFD", text.lower())
    return re.findall(r"\w+", "".join(c for c in norm if not unicodedata.combining(c)))


@contextmanager
def _connect(db_path: str | Path):
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id TEXT PRIMARY KEY, source TEXT NOT NULL, page INTEGER NOT NULL, "
            "text TEXT NOT NULL, embedding BLOB)"
        )
        yield conn
        conn.commit()
    finally:
        conn.close()


def parse(path: str | Path, backend: str = "ocria-nano", models_dir: str | Path | None = None) -> list[dict]:
    """Extract [{n, text}] pages from a document or image."""
    p = Path(path)
    if p.suffix.lower() in TEXT_EXTS:
        return [{"n": 1, "text": p.read_text(encoding="utf-8")}]
    if models_dir is not None:
        os.environ.setdefault("LITEPARSE_MODEL_DIR", str(models_dir))
    from liteparse import LiteParse

    res = LiteParse(ocr_backend=backend, output_format="markdown", quiet=True).parse(str(p))
    return [{"n": page.page_num, "text": page.markdown or page.text} for page in res.pages]


def chunk(pages: list[dict], source: str, max_chars: int = 1200) -> list[dict]:
    """Split parsed pages into {id, source, page, text} chunks."""
    rows: list[tuple[int, str]] = []
    for page in pages:
        text = re.sub(r"!\[\]\([^)]*\)", "", page["text"])
        buf = ""
        for block in [b.strip() for b in text.split("\n\n") if b.strip()]:
            # shortcut: a single block over max_chars stays whole, split if retrieval gets noisy
            if buf and len(buf) + len(block) > max_chars:
                rows.append((page["n"], buf))
                buf = ""
            buf = f"{buf}\n\n{block}" if buf else block
        if buf:
            rows.append((page["n"], buf))
    return [{"id": f"{source}#{i}", "source": source, "page": n, "text": t} for i, (n, t) in enumerate(rows)]


def embed(texts: list[str], model_dir: str | Path) -> np.ndarray:
    """Embed texts using an ONNX model + tokenizer.json in model_dir."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    import onnxruntime as ort
    from tokenizers import Tokenizer

    mdir = Path(model_dir)
    onnx_path = mdir / "model.onnx"
    if not onnx_path.exists():
        onnx_path = mdir / "onnx" / "model.onnx"
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=512)
    enc = tok.encode_batch(texts)

    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in session.get_inputs()}
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = np.zeros_like(ids)

    hidden = session.run(None, feed)[0]
    mask_f = mask[..., None].astype(np.float32)
    pooled = (hidden * mask_f).sum(axis=1) / mask_f.sum(axis=1).clip(min=1e-9)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
    return (pooled / norms).astype(np.float32)


def ingest(
    path: str | Path,
    db_path: str | Path = "ocr_rag.db",
    model_dir: str | Path | None = None,
    backend: str = "ocria-nano",
    models_dir: str | Path | None = None,
    max_chars: int = 1200,
) -> int:
    """Parse, chunk, optionally embed, and store a file or directory in SQLite. Returns chunk count."""
    target = Path(path)
    if target.is_dir():
        files = [(f, f.relative_to(target).as_posix()) for f in sorted(target.rglob("*")) if f.suffix.lower() in EXTS]
    else:
        files = [(target, target.name)]

    all_chunks: list[dict] = []
    for f, source in files:
        all_chunks.extend(chunk(parse(f, backend=backend, models_dir=models_dir), source=source, max_chars=max_chars))
    if not all_chunks:
        return 0

    vecs = embed(["passage: " + c["text"] for c in all_chunks], model_dir) if model_dir and Path(model_dir).exists() else None
    rows = [
        (c["id"], c["source"], c["page"], c["text"], vecs[i].tobytes() if vecs is not None else None)
        for i, c in enumerate(all_chunks)
    ]
    with _connect(db_path) as conn:
        conn.executemany("INSERT OR REPLACE INTO chunks (id, source, page, text, embedding) VALUES (?, ?, ?, ?, ?)", rows)
    return len(rows)


def query(
    question: str,
    db_path: str | Path = "ocr_rag.db",
    k: int = 5,
    model_dir: str | Path | None = None,
) -> list[dict]:
    """Retrieve top-k matching chunks from SQLite using ONNX embeddings or BM25 fallback."""
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT id, source, page, text, embedding FROM chunks").fetchall()
    if not rows:
        return []

    if model_dir and Path(model_dir).exists() and all(r[4] is not None for r in rows):
        mat = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
        q_vec = embed(["query: " + question], model_dir)[0]
        scores = mat @ q_vec
    else:
        q_toks = _tok(question)
        try:
            from rank_bm25 import BM25Okapi

            scores = np.array(BM25Okapi([_tok(r[3]) for r in rows]).get_scores(q_toks), dtype=np.float32)
        except ImportError:
            # shortcut: simple token-overlap fallback when rank-bm25 is not installed
            q_set = set(q_toks)
            scores = np.array([len(q_set & set(_tok(r[3]))) for r in rows], dtype=np.float32)

    top_idx = [i for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]
    return [
        {"id": rows[i][0], "source": rows[i][1], "page": rows[i][2], "text": rows[i][3], "score": float(scores[i])}
        for i in top_idx
    ]
