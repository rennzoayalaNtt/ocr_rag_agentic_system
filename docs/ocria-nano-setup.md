# Offline setup (CPU only)

Do this once on a machine with internet, then copy the folders to the offline machine.

## 1. OCR model (`ocria-nano`), needed for PDFs and images only

```powershell
$env:LITEPARSE_MODEL_DIR = "E:\models\liteparse"
lit models pull ocria-nano
```

Copy that folder offline and set `LITEPARSE_MODEL_DIR` to it, or pass `models_dir=` to `ingest`/`parse`.
`.txt` and `.md` files need no OCR model.

## 2. Embedding model (optional, enables hybrid search)

Download an ONNX export from Hugging Face, for example `intfloat/multilingual-e5-small`. The folder must contain
`tokenizer.json` and `model.onnx` (or `onnx/model.onnx`). Pass it as `model_dir=`.

## Notes

- Keep one model per database. Using a different model on an existing db raises `ValueError`.
- A `model_dir` that does not exist raises `FileNotFoundError`. It never silently falls back to keyword search.
- Re-running `ingest` only processes new or changed files. Use `delete("file.pdf", db_path=...)` to drop a document.
