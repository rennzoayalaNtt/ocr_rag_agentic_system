"""Embeddable OCR + RAG Python module."""
import logging
from importlib.metadata import PackageNotFoundError, version

from ocr_rag.pipeline import chunk, delete, embed, format_context, ingest, parse, query

logging.getLogger("ocr_rag").addHandler(logging.NullHandler())

try:
    __version__ = version("ocr-rag")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = ["parse", "chunk", "embed", "ingest", "delete", "query", "format_context", "__version__"]
