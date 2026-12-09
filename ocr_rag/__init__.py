"""Embeddable OCR + RAG Python module."""
from ocr_rag.pipeline import chunk, embed, ingest, parse, query

__all__ = ["parse", "chunk", "embed", "ingest", "query"]
