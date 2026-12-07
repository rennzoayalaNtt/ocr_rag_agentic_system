"""Shared paths. Override with env vars: OCR_RAG_MODELS (models dir), EMBED_MODEL (folder name or path)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = ROOT / "index"
MODELS = Path(os.environ.get("OCR_RAG_MODELS", ROOT / "models"))
EMBED_MODEL = MODELS / os.environ.get("EMBED_MODEL", "multilingual-e5-small")

os.environ.setdefault("LITEPARSE_MODEL_DIR", str(MODELS))


def load_chunks():
    return [json.loads(l) for f in sorted((DATA / "chunks").rglob("*.jsonl")) for l in f.read_text(encoding="utf-8").splitlines()]
