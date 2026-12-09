# ocr-rag

Embeddable local OCR + RAG Python module (`parse`, `chunk`, `embed`, SQLite store, `ingest`, `query`).

## Install

```powershell
pip install -e E:\projects\ocr_rag_agentic_system
# or from git:
pip install "git+https://github.com/<user>/ocr_rag_agentic_system.git"
```

## Usage

BM25 keyword retrieval (no embedding model needed):

```python
from ocr_rag import ingest, query

ingest("docs/", db_path="rag.db")
hits = query("monto total factura", db_path="rag.db", k=5)
print(hits[0]["source"], hits[0]["page"], hits[0]["text"])
```

Semantic retrieval with an ONNX embedding model (`model.onnx` + `tokenizer.json`):

```python
from ocr_rag import ingest, query

ingest("docs/", db_path="rag.db", model_dir="models/multilingual-e5-small")
hits = query("monto total factura", db_path="rag.db", model_dir="models/multilingual-e5-small")
print(hits[0]["score"], hits[0]["text"])
```

## Models

- **OCR (`ocria-nano`)**: required for PDF/image OCR via `LiteParse` (`.txt`/`.md` files need no OCR model). Pull with `lit models pull ocria-nano` after setting `LITEPARSE_MODEL_DIR`. See [docs/ocria-nano-setup.md](docs/ocria-nano-setup.md) for offline setup.
- **Embeddings (optional)**: any Hugging Face ONNX export containing `model.onnx` (or `onnx/model.onnx`) and `tokenizer.json` (e.g., `intfloat/multilingual-e5-small`).

## Test

```powershell
python -m unittest discover -s tests -v
```
