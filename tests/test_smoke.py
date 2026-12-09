import tempfile
import unittest
from pathlib import Path

from ocr_rag import ingest, query


class TestSmoke(unittest.TestCase):
    def test_ingest_and_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            doc = tmp_path / "sample.txt"
            doc.write_text(
                "La factura 1042 corresponde a servicios de mantenimiento.\n\n"
                "El monto total a pagar es 2500 dolares antes del viernes.",
                encoding="utf-8",
            )
            db = tmp_path / "rag.db"
            count = ingest(doc, db_path=db)
            self.assertEqual(count, 1)

            hits = query("monto total factura 1042", db_path=db, k=3)
            self.assertTrue(hits)
            self.assertIn("2500 dolares", hits[0]["text"])
            self.assertEqual(hits[0]["source"], "sample.txt")
            self.assertEqual(hits[0]["page"], 1)


if __name__ == "__main__":
    unittest.main()
