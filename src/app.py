"""py -m streamlit run src/app.py : GUI for non-technical users (upload -> process -> ask).
Runs the existing scripts as subprocesses, so the CLI and the GUI always behave the same."""
import os
import subprocess
import sys

import streamlit as st
from config import DATA, EMBED_MODEL, INDEX, ROOT, load_chunks
from liteparse import models

EXTS = ["pdf", "png", "jpg", "jpeg", "tif", "tiff"]
RAW = DATA / "raw"
EMB = INDEX / "emb.npy"


def run(script, *args, key=""):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"} | ({"GEMINI_API_KEY": key} if key else {})
    p = subprocess.run([sys.executable, str(ROOT / "src" / script), *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    return p.returncode == 0, (p.stdout if p.returncode == 0 else p.stderr or p.stdout).strip()


def ocr_ready():
    return any(m.name == "ocria-nano" and m.complete for m in models.list())


def delete(name):
    for p in (RAW / name, DATA / "ocr" / f"{name}.json", DATA / "chunks" / f"{name}.jsonl"):
        p.unlink(missing_ok=True)
    if EMB.exists():  # row i = chunk i, so removing chunks means rebuilding the index
        EMB.unlink()
        if load_chunks() and EMBED_MODEL.exists():
            run("index.py")


st.set_page_config(page_title="OCR-RAG", page_icon="📄")
st.title("Pregunta a tus documentos")
ss = st.session_state
ss.setdefault("up_key", 0)

with st.sidebar:
    key = st.text_input("Clave de Gemini (opcional)", type="password", help="Sin clave solo se muestran los fragmentos encontrados, sin respuesta redactada.")
    if ocr_ready():
        st.success("Modelo OCR instalado")
    else:
        st.error("Falta el modelo OCR (ocria-nano).")
        if st.button("Intentar descargar el modelo OCR"):
            with st.spinner("Descargando (~49 MB)..."):
                try:
                    models.pull("ocria-nano", quiet=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"No se pudo descargar (¿Hugging Face bloqueado?): {e}")
        folder = st.text_input("O instalar desde una carpeta", help="Carpeta con los archivos del modelo, copiada de otro equipo.")
        if st.button("Instalar desde carpeta", disabled=not folder):
            try:
                models.pull("ocria-nano", from_dir=folder, quiet=True)
                st.rerun()
            except Exception as e:
                st.error(f"No se pudo instalar: {e}")
    if not EMBED_MODEL.exists():
        st.info("Sin modelo de embeddings: se usa búsqueda por palabras clave.")

st.header("1. Documentos")
RAW.mkdir(parents=True, exist_ok=True)
uploads = st.file_uploader("PDF o imágenes", type=EXTS, accept_multiple_files=True, key=f"up{ss.up_key}")
if uploads:
    for u in uploads:
        (RAW / u.name).write_bytes(u.getbuffer())
    ss.up_key += 1  # empties the uploader so a deleted file is not saved again on rerun
    st.rerun()
files = sorted(p.name for p in RAW.iterdir() if p.suffix.lstrip(".").lower() in EXTS)
if not files:
    st.caption("Ningún documento todavía.")
for name in files:
    c1, c2, c3 = st.columns([6, 2, 2])
    c1.write(name)
    c2.caption("procesado" if (DATA / "ocr" / f"{name}.json").exists() else "pendiente")
    if c3.button("Eliminar", key=f"del-{name}"):
        delete(name)
        st.rerun()

if st.button("Procesar documentos", disabled=not files, type="primary"):
    with st.status("Procesando...", expanded=True) as status:
        steps = [("Leyendo texto (OCR, solo documentos nuevos)", ["ocr.py"]), ("Dividiendo en fragmentos", ["chunk.py"])]
        if EMBED_MODEL.exists():
            steps.append(("Creando índice de búsqueda", ["index.py"]))
        else:
            EMB.unlink(missing_ok=True)  # a stale index would block ask.py
        for label, cmd in steps:
            st.write(label)
            ok, out = run(*cmd)
            if not ok:
                status.update(label="Error", state="error")
                st.code(out)
                st.stop()
        status.update(label="Listo", state="complete")

st.header("2. Pregunta")
q = st.text_input("Tu pregunta")
k = st.slider("Fragmentos a consultar", 1, 10, 5)
if st.button("Preguntar", disabled=not q):
    with st.spinner("Buscando..."):
        ok, out = run("ask.py", q, "-k", str(k), key=key)
    (st.markdown if ok else st.error)(out)
