"""Embeddable OCR + RAG pipeline: parse, chunk, embed (ONNX), SQLite store, ingest, query."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sqlite3
import textwrap
import unicodedata
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger("ocr_rag")

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".txt", ".md"}
TEXT_EXTS = {".txt", ".md"}
BATCH = 32
RRF_K = 60


def _tok(text: str) -> list[str]:
    norm = unicodedata.normalize("NFD", text.lower())
    return re.findall(r"\w+", "".join(c for c in norm if not unicodedata.combining(c)))


@contextmanager
def _connect(db_path: str | Path):
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id TEXT PRIMARY KEY, source TEXT NOT NULL, page INTEGER NOT NULL, "
            "text TEXT NOT NULL, embedding BLOB);"
            "CREATE TABLE IF NOT EXISTS files (source TEXT PRIMARY KEY, hash TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        )
        yield conn
        conn.commit()
    finally:
        conn.close()


def _model_name(model_dir: str | Path | None) -> str | None:
    return Path(model_dir).name if model_dir else None


def _require_model(model_dir: str | Path | None) -> None:
    if model_dir and not Path(model_dir).exists():
        raise FileNotFoundError(f"embedding model dir not found: {model_dir} (needs model.onnx + tokenizer.json)")


def _prefixes(model_dir: str | Path) -> tuple[str, str]:
    # shortcut: only E5 models need prefixes, add other families here when you use them
    return ("query: ", "passage: ") if "e5" in Path(model_dir).name.lower() else ("", "")


def _read_text(p: Path) -> str:
    raw = p.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # shortcut: assume cp1252 (common for legacy Windows files), undecodable bytes become U+FFFD
        return raw.decode("cp1252", errors="replace")


def parse(path: str | Path, backend: str = "ocria-nano", models_dir: str | Path | None = None, plain: bool = False, ocr: bool = True) -> list[dict]:
    """Extract [{n, text}] pages from a document or image (markdown, or plain text with plain=True; ocr=False reads the text layer only)."""
    p = Path(path)
    if p.suffix.lower() in TEXT_EXTS:
        return [{"n": 1, "text": _read_text(p)}]
    from liteparse import LiteParse

    prev = os.environ.get("LITEPARSE_MODEL_DIR")
    if models_dir is not None and prev is None:
        os.environ["LITEPARSE_MODEL_DIR"] = str(models_dir)
    try:
        res = LiteParse(ocr_enabled=ocr, ocr_backend=backend, output_format="markdown", quiet=True).parse(str(p))
    except Exception as e:
        # shortcut: liteparse exposes no error code, so match its message; upgrade if it ever adds one
        if "models not found" in str(e):
            raise FileNotFoundError(str(e)) from e
        raise
    finally:
        if prev is None:
            os.environ.pop("LITEPARSE_MODEL_DIR", None)
    return [{"n": page.page_num, "text": page.text if plain else page.markdown or page.text} for page in res.pages]


def _split(block: str, n: int) -> list[str]:
    """Split a block longer than n chars on line boundaries (long lines on word boundaries)."""
    out: list[str] = []
    buf = ""
    for line in block.split("\n"):
        for piece in textwrap.wrap(line, n) or [""] if len(line) > n else [line]:
            if buf and len(buf) + len(piece) + 1 > n:
                out.append(buf)
                buf = ""
            buf = f"{buf}\n{piece}" if buf else piece
    if buf:
        out.append(buf)
    return out


def chunk(pages: list[dict], source: str, max_chars: int = 1200) -> list[dict]:
    """Split parsed pages into {id, source, page, text} chunks of at most max_chars (no overlap)."""
    rows: list[tuple[int, str]] = []
    for page in pages:
        text = re.sub(r"!\[\]\([^)]*\)", "", page["text"])
        buf = ""
        for block in [b.strip() for b in text.split("\n\n") if b.strip()]:
            for part in _split(block, max_chars) if len(block) > max_chars else [block]:
                if buf and len(buf) + len(part) + 2 > max_chars:
                    rows.append((page["n"], buf))
                    buf = ""
                buf = f"{buf}\n\n{part}" if buf else part
        if buf:
            rows.append((page["n"], buf))
    return [{"id": f"{source}#{i}", "source": source, "page": n, "text": t} for i, (n, t) in enumerate(rows)]


@lru_cache(maxsize=2)
def _load_model(model_dir: str):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    mdir = Path(model_dir)
    onnx_path = mdir / "model.onnx"
    if not onnx_path.exists():
        onnx_path = mdir / "onnx" / "model.onnx"
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=512)
    return tok, ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def embed(texts: list[str], model_dir: str | Path) -> np.ndarray:
    """Embed texts (batched, CPU) using an ONNX model + tokenizer.json in model_dir."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    _require_model(model_dir)
    tok, session = _load_model(str(model_dir))
    input_names = {inp.name for inp in session.get_inputs()}
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok.encode_batch(texts[i : i + BATCH])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = session.run(None, feed)[0]
        mask_f = mask[..., None].astype(np.float32)
        pooled = (hidden * mask_f).sum(axis=1) / mask_f.sum(axis=1).clip(min=1e-9)
        out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12))
    return np.vstack(out).astype(np.float32)


def _bm25(docs: list[list[str]], query_toks: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25 with smoothed IDF (always >= 0, so tiny corpora still match)."""
    n = len(docs)
    avg = (sum(map(len, docs)) / n) or 1.0
    df = Counter(t for d in docs for t in set(d))
    scores = np.zeros(n, dtype=np.float32)
    for i, d in enumerate(docs):
        tf = Counter(d)
        for t in set(query_toks):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                scores[i] += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
    return scores


def _file_hash(path: Path, max_chars: int, model: str | None) -> str:
    h = hashlib.sha256(path.read_bytes())
    h.update(f"|{max_chars}|{model}".encode())
    return h.hexdigest()


def ingest(
    path: str | Path,
    db_path: str | Path = "ocr_rag.db",
    model_dir: str | Path | None = None,
    backend: str = "ocria-nano",
    models_dir: str | Path | None = None,
    max_chars: int = 1200,
    prune: bool = False,
    plain: bool = False,
    ocr: bool = True,
) -> int:
    """Parse, chunk, optionally embed, and store a file or directory in SQLite.

    Unchanged files are skipped (no re-OCR); changed files replace their old chunks.
    With prune=True and a directory target, documents no longer in the directory are removed
    (leave it off if the db also holds documents ingested from other places).
    A file that fails to parse is logged and skipped; a missing optional dependency (ImportError) or
    missing OCR model (FileNotFoundError) raises.
    Each file is committed on its own. Returns the number of chunks written.
    """
    _require_model(model_dir)
    name = _model_name(model_dir)
    target = Path(path)
    if target.is_dir():
        files = [(f, f.relative_to(target).as_posix()) for f in sorted(target.rglob("*")) if f.suffix.lower() in EXTS]
    else:
        files = [(target, target.name)]

    total = 0
    with _connect(db_path) as conn:
        if name:
            row = conn.execute("SELECT value FROM meta WHERE key='model'").fetchone()
            if row and row[0] != name:
                raise ValueError(f"db was embedded with model '{row[0]}', not '{name}'; use a new db or the same model")
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('model', ?)", (name,))
            conn.commit()
        for f, source in files:
            digest = _file_hash(f, max_chars, name) + f"|{plain}|{ocr}"
            row = conn.execute("SELECT hash FROM files WHERE source=?", (source,)).fetchone()
            if row and row[0] == digest:
                continue
            try:
                chunks = chunk(parse(f, backend=backend, models_dir=models_dir, plain=plain, ocr=ocr), source=source, max_chars=max_chars)
                vecs = embed([_prefixes(model_dir)[1] + c["text"] for c in chunks], model_dir) if name and chunks else None
            except (ImportError, FileNotFoundError):  # missing extra or OCR model is a setup error, not a bad file
                raise
            except Exception:
                log.exception("skipping %s", source)
                continue
            conn.execute("DELETE FROM chunks WHERE source=?", (source,))
            conn.executemany(
                "INSERT INTO chunks (id, source, page, text, embedding) VALUES (?, ?, ?, ?, ?)",
                [(c["id"], c["source"], c["page"], c["text"], vecs[i].tobytes() if vecs is not None else None) for i, c in enumerate(chunks)],
            )
            conn.execute("INSERT OR REPLACE INTO files (source, hash) VALUES (?, ?)", (source, digest))
            conn.commit()  # per file: keeps progress on interrupt and frees the write lock during slow OCR
            total += len(chunks)
        if prune and target.is_dir():
            keep = {source for _, source in files}
            for (source,) in conn.execute("SELECT source FROM files").fetchall():
                if source not in keep:
                    conn.execute("DELETE FROM chunks WHERE source=?", (source,))
                    conn.execute("DELETE FROM files WHERE source=?", (source,))
    return total


def delete(source: str, db_path: str | Path = "ocr_rag.db") -> int:
    """Remove a document (by its source name) from the store. Returns chunks removed."""
    with _connect(db_path) as conn:
        n = conn.execute("DELETE FROM chunks WHERE source=?", (source,)).rowcount
        conn.execute("DELETE FROM files WHERE source=?", (source,))
    return n


def query(
    question: str,
    db_path: str | Path = "ocr_rag.db",
    k: int = 5,
    model_dir: str | Path | None = None,
    min_sim: float | None = None,
) -> list[dict]:
    """Retrieve top-k chunks: BM25, fused (reciprocal rank) with ONNX cosine when embeddings exist.

    min_sim (hybrid only): drop chunks with no keyword match and cosine below this value, so an
    empty list means "not in the documents". Cosine values are model-specific; calibrate it on the
    "similarity" field of real hits (E5 models score unrelated text high, often 0.7+).
    """
    _require_model(model_dir)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT id, source, page, text, embedding FROM chunks").fetchall()
        meta = conn.execute("SELECT value FROM meta WHERE key='model'").fetchone()
    if not rows:
        return []

    bm = _bm25([_tok(r[3]) for r in rows], _tok(question))
    ranked = [[int(i) for i in np.argsort(bm)[::-1] if bm[i] > 0]]
    sims = None
    if model_dir and all(r[4] is not None for r in rows):
        if meta and meta[0] != _model_name(model_dir):
            raise ValueError(f"db was embedded with model '{meta[0]}', not '{_model_name(model_dir)}'")
        mat = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
        sims = mat @ embed([_prefixes(model_dir)[0] + question], model_dir)[0]
        ranked.append([int(i) for i in np.argsort(sims)[::-1] if min_sim is None or bm[i] > 0 or sims[i] >= min_sim])
    scores: dict[int, float] = {}
    for ranking in ranked:
        for rank, i in enumerate(ranking):
            scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
    if len(ranked) == 1:  # keep raw BM25 scores when there is nothing to fuse
        scores = {i: float(bm[i]) for i in ranked[0]}
    top = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [
        {"id": rows[i][0], "source": rows[i][1], "page": rows[i][2], "text": rows[i][3], "score": scores[i],
         **({"similarity": float(sims[i])} if sims is not None else {})}
        for i in top
    ]


def format_context(hits: list[dict]) -> str:
    """Render hits as a citation-tagged context block for an LLM prompt."""
    return "\n\n".join(f"[{h['source']}, p.{h['page']}]\n{h['text']}" for h in hits)
