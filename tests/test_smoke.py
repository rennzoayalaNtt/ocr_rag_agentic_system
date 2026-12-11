import logging
import shutil
import sqlite3
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from ocr_rag import chunk, delete, format_context, ingest, query
from ocr_rag import pipeline

DATA = Path(__file__).parent / "data"


def fake_embed(texts, model_dir):
    # hashed bag-of-words: cosine ~ lexical overlap, deterministic, no model files needed
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in pipeline._tok(t):
            out[i, zlib.crc32(w.encode()) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-12)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.db = self.dir / "rag.db"
        logging.disable(logging.CRITICAL)

    def tearDown(self):
        logging.disable(logging.NOTSET)
        self._tmp.cleanup()

    def test_ingest_and_query(self):
        doc = self.dir / "sample.txt"
        doc.write_text(
            "La factura 1042 corresponde a servicios de mantenimiento.\n\n"
            "El monto total a pagar es 2500 dolares antes del viernes.",
            encoding="utf-8",
        )
        self.assertEqual(ingest(doc, db_path=self.db), 1)
        hits = query("monto total factura 1042", db_path=self.db, k=3)
        self.assertIn("2500 dolares", hits[0]["text"])
        self.assertEqual((hits[0]["source"], hits[0]["page"]), ("sample.txt", 1))
        self.assertIn("[sample.txt, p.1]", format_context(hits))

    def test_bm25_on_tiny_corpus(self):
        docs = self.dir / "docs"
        docs.mkdir()
        (docs / "a.txt").write_text("gatos y perros", encoding="utf-8")
        (docs / "b.txt").write_text("la tesis habla de gatos", encoding="utf-8")
        ingest(docs, db_path=self.db)
        self.assertEqual({h["source"] for h in query("gatos", db_path=self.db)}, {"a.txt", "b.txt"})
        self.assertEqual(query("inexistente", db_path=self.db), [])

    def test_incremental_update_and_delete(self):
        doc = self.dir / "a.txt"
        doc.write_text("alpha beta", encoding="utf-8")
        self.assertEqual(ingest(doc, db_path=self.db), 1)
        self.assertEqual(ingest(doc, db_path=self.db), 0)  # unchanged: skipped
        doc.write_text("gamma delta", encoding="utf-8")
        self.assertEqual(ingest(doc, db_path=self.db), 1)
        self.assertEqual(query("alpha", db_path=self.db), [])  # stale chunk gone
        self.assertEqual(delete("a.txt", db_path=self.db), 1)
        self.assertEqual(query("gamma", db_path=self.db), [])

    def test_bad_file_is_skipped(self):
        docs = self.dir / "docs"
        docs.mkdir()
        (docs / "bad.txt").write_text("x", encoding="utf-8")
        (docs / "ok.txt").write_text("texto valido", encoding="utf-8")
        real = pipeline.parse

        def flaky(path, **kw):
            if path.name == "bad.txt":
                raise ValueError("corrupt")
            return real(path, **kw)

        with mock.patch.object(pipeline, "parse", flaky):
            self.assertEqual(ingest(docs, db_path=self.db), 1)

    def test_legacy_encoding_is_read(self):
        doc = self.dir / "cp.txt"
        doc.write_bytes("canci\u00f3n de oto\u00f1o".encode("cp1252"))
        self.assertEqual(ingest(doc, db_path=self.db), 1)
        self.assertTrue(query("cancion otono", db_path=self.db))

    def test_missing_optional_dependency_raises(self):
        pdf = self.dir / "a.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        with mock.patch.dict(sys.modules, {"liteparse": None}):
            with self.assertRaises(ImportError):
                ingest(pdf, db_path=self.db)

    def test_missing_ocr_model_raises(self):
        pdf = self.dir / "a.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        fake = mock.MagicMock()
        fake.LiteParse.return_value.parse.side_effect = RuntimeError("OCR failed: ocria-nano models not found in X")
        with mock.patch.dict(sys.modules, {"liteparse": fake}):
            with self.assertRaises(FileNotFoundError):
                ingest(pdf, db_path=self.db)

    def test_progress_is_committed_per_file(self):
        docs = self.dir / "docs"
        docs.mkdir()
        (docs / "a.txt").write_text("alpha", encoding="utf-8")
        (docs / "b.txt").write_text("beta", encoding="utf-8")
        real = pipeline.parse
        seen = {}

        def spy(path, **kw):
            if path.name == "b.txt":  # a second writer must not be blocked while parsing
                other = sqlite3.connect(self.db, timeout=0.2)
                other.execute("INSERT OR REPLACE INTO meta VALUES ('x', 'y')")
                other.commit()
                other.close()
                seen["writer"] = True
                raise KeyboardInterrupt
            return real(path, **kw)

        with mock.patch.object(pipeline, "parse", spy):
            with self.assertRaises(KeyboardInterrupt):
                ingest(docs, db_path=self.db)
        self.assertTrue(seen["writer"])
        self.assertTrue(query("alpha", db_path=self.db))  # a.txt survived the interrupt

    def test_chunk_respects_max_chars(self):
        pages = [{"n": 1, "text": "palabra " * 500}]
        self.assertTrue(all(len(c["text"]) <= 300 for c in chunk(pages, "x", max_chars=300)))

    def test_missing_model_dir_raises(self):
        with self.assertRaises(FileNotFoundError):
            query("x", db_path=self.db, model_dir=self.dir / "nope")

    def test_dummy_thesis_corpus(self):
        ingest(DATA, db_path=self.db)
        self.assertEqual(query("arsenico OMS", db_path=self.db)[0]["source"], "laboratorio.txt")
        self.assertEqual(query("retroceso glaciar Andes", db_path=self.db)[0]["source"], "glaciares.md")
        self.assertEqual(query("perdidas de cosecha sequia", db_path=self.db)[0]["source"], "agricultura.md")

    def test_prune_removes_deleted_files(self):
        docs = self.dir / "docs"
        shutil.copytree(DATA, docs)
        ingest(docs, db_path=self.db)
        (docs / "laboratorio.txt").unlink()
        ingest(docs, db_path=self.db)
        self.assertTrue(query("arsenico", db_path=self.db))  # kept without prune
        ingest(docs, db_path=self.db, prune=True)
        self.assertEqual(query("arsenico", db_path=self.db), [])
        self.assertTrue(query("glaciar", db_path=self.db))

    def test_min_sim_means_not_in_documents(self):
        model = self.dir / "fake-model"
        model.mkdir()
        with mock.patch.object(pipeline, "embed", fake_embed):
            ingest(DATA, db_path=self.db, model_dir=model)
            hits = query("glaciares andes", db_path=self.db, model_dir=model, min_sim=0.3)
            self.assertEqual(hits[0]["source"], "glaciares.md")
            self.assertIn("similarity", hits[0])
            self.assertTrue(query("zzz qqq", db_path=self.db, model_dir=model))  # no filter: always k hits
            self.assertEqual(query("zzz qqq", db_path=self.db, model_dir=model, min_sim=0.3), [])


if __name__ == "__main__":
    unittest.main()
