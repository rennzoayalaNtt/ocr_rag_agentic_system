"""py src/fetch_model.py : download multilingual-e5-small into models/ (skips if present).
Tries the official Hugging Face repo, then a GitHub LFS mirror (for networks that block Hugging Face)."""
import json
import os
import urllib.request as rq

from config import EMBED_MODEL

HF_REPO = "intfloat/multilingual-e5-small"
GH_REPO = "P1-AI/multilingual-e5-small"  # third-party mirror, not official
WEIGHTS = "model.safetensors"
WEIGHTS_BYTES = 470_641_600


def get(url, path, total=None):
    for _ in range(20):  # GitHub drops long downloads; resume with Range
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if total and have >= total:
            return
        h = {"User-Agent": "ocr-rag"} | ({"Range": f"bytes={have}-"} if have else {})
        try:
            r = rq.urlopen(rq.Request(url, headers=h), timeout=60)
            have = have if r.status == 206 else 0
            with open(path, "ab" if have else "wb") as f:
                while c := r.read(1 << 20):
                    f.write(c)
            if not total:
                return
        except OSError as e:
            print("retry:", e)
    raise SystemExit(f"download failed: {url}")


def from_github():
    api = f"https://api.github.com/repos/{GH_REPO}/git/trees/HEAD?recursive=1"
    tree = json.load(rq.urlopen(rq.Request(api, headers={"User-Agent": "ocr-rag"}), timeout=30))["tree"]
    for i in tree:
        p = i["path"]
        if i["type"] != "blob" or p in ("README.md", ".gitattributes"):
            continue
        os.makedirs((EMBED_MODEL / p).parent, exist_ok=True)
        if p == WEIGHTS:  # LFS object: raw.githubusercontent only serves the pointer
            get(f"https://media.githubusercontent.com/media/{GH_REPO}/HEAD/{p}", str(EMBED_MODEL / p), WEIGHTS_BYTES)
        else:
            get(f"https://raw.githubusercontent.com/{GH_REPO}/HEAD/{p}", str(EMBED_MODEL / p))


if (EMBED_MODEL / WEIGHTS).exists() and (EMBED_MODEL / WEIGHTS).stat().st_size == WEIGHTS_BYTES:
    raise SystemExit(f"already present: {EMBED_MODEL}")
try:
    from huggingface_hub import snapshot_download

    snapshot_download(HF_REPO, local_dir=str(EMBED_MODEL), allow_patterns=["*.json", WEIGHTS, "sentencepiece.bpe.model", "1_Pooling/*"])
except Exception as e:  # blocked network, 403, offline...
    print(f"Hugging Face failed ({type(e).__name__}); trying GitHub mirror")
    from_github()
size = (EMBED_MODEL / WEIGHTS).stat().st_size
assert size == WEIGHTS_BYTES, f"{WEIGHTS} is {size} bytes, expected {WEIGHTS_BYTES}"
print("ok", EMBED_MODEL)
