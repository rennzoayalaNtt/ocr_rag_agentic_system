# Changelog

## Unreleased

- `ingest` raises `FileNotFoundError` when the OCR model is missing instead of silently skipping every PDF.

## 0.1.0

- Embeddable module: `parse`, `chunk`, `embed`, `ingest`, `query`, `delete`, `format_context`.
- Incremental ingest, hybrid BM25 + ONNX retrieval, `prune`, `min_sim`.
- Optional extras: `ocr`, `embeddings`, `all`.
