# ocr-rag

Embeddable local OCR + RAG Python module: parse documents, chunk, optionally embed (ONNX, CPU), store in SQLite, retrieve with BM25 (plus cosine when embeddings exist). No server, no network calls at runtime.

## Install

```powershell
pip install "ocr-rag[all] @ git+https://github.com/rennzoayalaNtt/ocr_rag_agentic_system.git@v0.1.0"
# local checkout (development):
pip install -e ".[all]"
```

| Install | Adds | Enables |
|---|---|---|
| base | `numpy` | BM25 over `.txt` / `.md` |
| `[ocr]` | `liteparse` | PDF and image parsing (needs the OCR model, see Models) |
| `[embeddings]` | `onnxruntime`, `tokenizers` | hybrid semantic retrieval (needs an embedding model) |
| `[all]` | both | everything |

Requires Python >= 3.12 (tested on 3.13).

## API contract (for agents and host code)

All functions are importable from `ocr_rag`. Paths may be `str` or `Path`.

| Function | Returns | Notes |
|---|---|---|
| `ingest(path, db_path="ocr_rag.db", model_dir=None, backend="ocria-nano", models_dir=None, max_chars=1200, prune=False)` | `int`: chunks written | `path` is a file or a directory (recursive). Supported: `.pdf .png .jpg .jpeg .tif .tiff .txt .md`; other files are ignored. |
| `query(question, db_path="ocr_rag.db", k=5, model_dir=None, min_sim=None)` | `list[dict]`, best first | `[]` if the db is empty or nothing matches. |
| `delete(source, db_path="ocr_rag.db")` | `int`: chunks removed | `source` is the name stored in hits (see below). |
| `format_context(hits)` | `str` | `"[source, p.N]\n<text>"` blocks joined by blank lines, for an LLM prompt. |
| `parse(path, backend, models_dir)`, `chunk(pages, source, max_chars)`, `embed(texts, model_dir)` | pages / chunks / `ndarray` | Building blocks; you rarely need them directly. |

Each hit from `query` is `{"id", "source", "page", "text", "score"}`, plus `"similarity"` (cosine) only in hybrid mode.

### Rules that are easy to get wrong

- **`model_dir` vs `models_dir` are different things.** `model_dir` is the *embedding* model folder (`ingest` and `query`). `models_dir` is the *OCR* model folder (`ingest` and `parse`).
- **Use the same `model_dir` for `ingest` and `query`.** A db is tied to one embedding model (by folder name); a different model raises `ValueError`. Use a new db to switch models.
- **Hybrid mode only works if every chunk has an embedding.** If you ingested without `model_dir` and then call `query(..., model_dir=...)`, it silently falls back to BM25 only (no `similarity` field). Ingest with `model_dir` to get semantic search.
- **`score` is not comparable across modes.** BM25-only: raw BM25 score. Hybrid: reciprocal-rank-fusion score (small numbers, about 0.01 to 0.03). Rank by order, do not threshold on `score`.
- **`min_sim` only applies in hybrid mode.** It drops chunks with no keyword match and cosine below the value, so `[]` means "not in the documents". Cosine is model-specific (E5 scores unrelated text high, often 0.7+): calibrate on real queries. Without `min_sim`, `query` always returns up to `k` hits when the db is non-empty and semantic search is on.
- **`source` naming:** for a directory ingest it is the path relative to that directory (posix slashes, e.g. `sub/a.pdf`); for a single-file ingest it is just the file name. Two different single files with the same name collide: the second replaces the first. Ingest the parent directory instead.
- **`page`** is 1-based; `.txt` / `.md` are always page 1.
- **`ingest` is incremental.** Unchanged files (same content, `max_chars`, and embedding model) are skipped and count 0. Changed files replace their old chunks. Each file is committed on its own, so an interrupted run keeps finished files.
- **`prune=True`** (directory targets only) deletes db documents no longer present in that directory. Leave it off if the db also holds documents from other places.
- **Errors:** a file that fails to parse is logged (logger `ocr_rag`) and skipped, so the return value can be lower than expected; enable logging to see why. A missing optional dependency raises `ImportError` (e.g. PDF without the `ocr` extra), and a missing OCR model raises `FileNotFoundError` (the message says to run `lit models pull ocria-nano`). A non-existent `model_dir` raises `FileNotFoundError`. A model mismatch raises `ValueError`.
- **`.txt` / `.md` encoding:** read as UTF-8, falling back to cp1252.
- **Not thread- or process-safe for concurrent heavy writes**, and `query` loads every chunk into memory per call (fine for thousands of chunks, not millions). Chunks do not overlap. E5 `query:` / `passage:` prefixes are applied only when the model folder name contains `e5`.

## Usage

BM25 keyword retrieval (no embedding model needed):

```python
from ocr_rag import ingest, query

ingest("docs/", db_path="rag.db")
hits = query("monto total factura", db_path="rag.db", k=5)
print(hits[0]["source"], hits[0]["page"], hits[0]["text"])
```

Hybrid retrieval with an ONNX embedding model:

```python
from ocr_rag import ingest, query

EMB = "models/multilingual-e5-small"
ingest("docs/", db_path="rag.db", model_dir=EMB)
hits = query("monto total factura", db_path="rag.db", model_dir=EMB, min_sim=0.8)
if not hits:
    print("not in the documents")
```

PDFs and images (OCR), then feeding an LLM with citations:

```python
from ocr_rag import ingest, query, format_context, delete

ingest("scans/", db_path="rag.db", models_dir="models/liteparse")
context = format_context(query("clausula de rescision", db_path="rag.db"))
delete("old.pdf", db_path="rag.db")
```

## Host-project notes

- Pass an explicit `db_path`; the default `ocr_rag.db` lands in the current working directory.
- `parse` sets `LITEPARSE_MODEL_DIR` from `models_dir` only for the duration of the call. If the variable is already set, it is left untouched and `models_dir` is ignored.
- The library installs no log handlers; configure the `ocr_rag` logger in your app.

## Models

Neither model ships with the package (`models/` is gitignored); your app must provide them:

```
models/
  liteparse/                   # OCR: the folder `lit models pull ocria-nano` fills; pass models_dir="models/liteparse"
  multilingual-e5-small/       # embeddings; pass model_dir="models/multilingual-e5-small"
    model.onnx                 # or onnx/model.onnx
    tokenizer.json
```

- **OCR (`ocria-nano`)**: needed only for PDF/image parsing. Pull with `lit models pull ocria-nano` after setting `LITEPARSE_MODEL_DIR`. See [docs/ocria-nano-setup.md](docs/ocria-nano-setup.md) for offline setup.
- **Embeddings (optional)**: any Hugging Face ONNX export with `model.onnx` (or `onnx/model.onnx`) and `tokenizer.json`, e.g. `intfloat/multilingual-e5-small`.

## Test

```powershell
python -m unittest discover -s tests -v
```

Tests cover `.txt` / `.md` and a fake embedder; the real OCR and ONNX paths are not tested in CI.

## License

[Unlicense](LICENSE) (public domain).
