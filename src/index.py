"""py src/index.py : data/chunks -> index/emb.npy (row i = chunk i). Needs models/multilingual-e5-small/"""
import numpy as np
from config import EMBED_MODEL, INDEX, load_chunks
from sentence_transformers import SentenceTransformer

chunks = load_chunks()
if not chunks:
    raise SystemExit("No chunks: run src/ocr.py and src/chunk.py first")
emb = SentenceTransformer(str(EMBED_MODEL)).encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
INDEX.mkdir(exist_ok=True)
np.save(INDEX / "emb.npy", emb)
print(f"{len(chunks)} chunks indexed")
