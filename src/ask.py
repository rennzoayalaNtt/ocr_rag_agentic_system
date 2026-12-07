"""py src/ask.py "pregunta" [-k 5]
Retrieval: embeddings if index/emb.npy exists (run index.py), else BM25.
LLM key (first found): GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY; none -> prints the chunks."""
import argparse
import os
import re
import unicodedata

import numpy as np
from config import EMBED_MODEL, INDEX, load_chunks

EMB = INDEX / "emb.npy"
SYSTEM = "Answer only from the numbered context. Cite sources as [source p.page]. If the context lacks the answer, say so. Reply in the question's language."


def tok(s):
    s = unicodedata.normalize("NFD", s.lower())
    return re.findall(r"\w+", "".join(c for c in s if not unicodedata.combining(c)))


ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("-k", type=int, default=5)
args = ap.parse_args()

chunks = load_chunks()
if not chunks:
    raise SystemExit("No chunks: put documents in data/raw, then run src/ocr.py and src/chunk.py")
if EMB.exists():
    from sentence_transformers import SentenceTransformer

    emb = np.load(EMB)
    if len(emb) != len(chunks):
        raise SystemExit("index/emb.npy is stale: rerun src/chunk.py and src/index.py")
    scores = emb @ SentenceTransformer(str(EMBED_MODEL)).encode("query: " + args.question, normalize_embeddings=True)
else:
    from rank_bm25 import BM25Okapi

    scores = BM25Okapi([tok(c["text"]) for c in chunks]).get_scores(tok(args.question))
top = [chunks[i] for i in np.argsort(scores)[::-1][: args.k] if scores[i] > 0]
if not top:
    raise SystemExit("No matching chunks.")
context = "\n\n".join(f"[{c['source']} p.{c['page']}]\n{c['text']}" for c in top)
prompt = f"Context:\n{context}\n\nQuestion: {args.question}"
model = os.environ.get("LLM_MODEL")

if os.environ.get("GEMINI_API_KEY"):
    from google import genai
    from google.genai import types

    r = genai.Client().models.generate_content(model=model or "gemini-2.5-flash", contents=prompt, config=types.GenerateContentConfig(system_instruction=SYSTEM))
    print(r.text)
elif os.environ.get("ANTHROPIC_API_KEY"):
    import anthropic

    r = anthropic.Anthropic().messages.create(model=model or "claude-sonnet-4-5", max_tokens=1024, system=SYSTEM, messages=[{"role": "user", "content": prompt}])
    print(r.content[0].text)
elif os.environ.get("OPENAI_API_KEY"):
    import openai

    r = openai.OpenAI().chat.completions.create(model=model or "gpt-4o-mini", messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    print(r.choices[0].message.content)
else:
    print("(no LLM key set; retrieved chunks only)\n\n" + context)
