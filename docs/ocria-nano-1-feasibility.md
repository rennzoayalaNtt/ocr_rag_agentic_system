# Executive Summary: OCRia-nano-1 as the OCR engine for ocr-rag

- **As of:** research date of this session (sources dated Nov 2026)
- **Scope:** Can OCRia-nano-1 be the OCR stage of a folder -> OCR -> RAG pipeline, and what hardware does it need? Local, CPU, general business documents.
- **Bottom line:** Yes for everyday documents (digital PDFs, reports, contracts, invoices, routine scans). It runs on CPU only, so no GPU is needed. Two blockers to check first: the **license** (personal/research by default; commercial use needs a deal with LlamaIndex) and your **document mix** (handwriting, charts and bad scans are out of scope).
- **Confidence:** Medium. The specs come from the vendor's own blog, docs and paper. I found no independent evaluation, and I could not read the Hugging Face model card (HTTP 403).

## Key findings

1. **What it is.** A pipeline of 7 small models (8.1M parameters in total): line detector, script router, 4 recognizers (Latin, CJK, right-to-left, ~17 other scripts), and LayoutNet for tables and layout. It runs through ONNX Runtime and is used **via LiteParse** (Apache 2.0), not on its own [1][2][3].
2. **Digital PDFs mostly skip OCR.** LiteParse reads the PDF's own text layer and only runs OCR on pages with no usable text, such as scans and embedded images [2]. Your pipeline will use OCR less than you might expect.
3. **Output suits RAG.** Markdown (with headings, lists and tables), JSON with bounding boxes, or plain text [2]. The bounding boxes help with page-level citations.
4. **Speed on CPU.** 426 ms/page on one core, 90% of pages under 862 ms, and 27.8 pages/s with 16 single-core workers [2][3].
5. **Accuracy (vendor-reported).** On ParseBench-2 it scores 59.2, against 48.7 for Tesseract, 55.1 for Indra and 52.5 for Marker. Its character error rate on the BHL set is 0.048, against 0.275 for Tesseract [1][3]. A ParseBench-2 score of 59 is far from perfect, so expect errors on tables.
6. **Footprint.** The models plus ONNX Runtime are 60-75 MB. Pages render at 250 dpi [1].
7. **Documented limits.** No chart model (charts stay as images). It is not for complex tables, handwriting, heavily degraded scans or scanned math. The vendor sends those to the larger OCRia-1 [2].
8. **License.** The weights use a modified OpenRAIL-M license, "available for personal and research use". Commercial use or anything beyond the standard license means contacting LlamaIndex [1][2]. I did not read the full license text.

## Decision implications

- **Check the license before building on it.** If this is for NTT DATA work and not personal or research use, you probably need a commercial agreement. Treat this as a go/no-go item.
- **Run a pilot first.** Pick about 50 representative pages (your real scans, tables and languages) and compare OCRia-nano-1 with Tesseract. The published benchmarks are on the vendor's own and public sets.
- **Keep the OCR stage swappable.** The folder design already isolates it: `data/raw` -> `data/ocr`. If the pilot fails on some documents, route only those to a larger model.
- **Handwriting, charts or poor scans are a mismatch.** If many of your documents are like that, use a VLM-based OCR instead.

## Hardware proposal

OCRia-nano-1 needs **no GPU**. The sizing below extrapolates from the published speeds. These are my estimates, so measure them in the pilot.

| Tier | Machine | Estimated throughput | Time for 10,000 pages | Time for 1,000,000 pages |
|---|---|---|---|---|
| Laptop / dev | 4 cores, 8 GB RAM | ~5-8 pages/s | ~20-35 min | not practical |
| Recommended | 8 cores, 16 GB RAM | ~12-14 pages/s | ~12-14 min | ~20 h |
| Bulk ingestion | 16 vCPU, 32 GB RAM | ~27.8 pages/s (published) | ~6 min | ~10 h |

- Throughput scaling is assumed linear with cores. The published figure is 27.8 pages/s on 16 single-core workers.
- **Memory:** I found no published RAM figure. Budget about 1 GB per worker plus headroom, then measure.
- **Disk:** negligible for the models. Plan for `data/raw` plus the OCR and chunk output (text is small compared with the source files).
- **The RAG stage is separate.** Embeddings can also run on CPU for small and medium corpora. A GPU only helps if you embed millions of chunks or run a large local LLM for answers.

## Integration sketch for ocr-rag

```bash
pip install liteparse
lit models pull ocria-nano
lit parse data/raw/<file>.pdf --format markdown   # -> data/ocr/
```

The Python API is `LiteParse(ocr_backend="ocria-nano").parse(path)`. `--ocr-language` is ignored because it detects the script itself [1]. Air-gapped installs are supported with `lit models pull ocria-nano --from <dir>` [1].

## Research question and method

Questions: what the model is, whether it fits RAG ingestion, what it needs to run, and what could stop adoption. I used the vendor's launch blog, the LiteParse docs and the arXiv abstract. These are primary sources but not independent.

## Evidence and source comparison

| Source | Type | Finding | Limitation |
|---|---|---|---|
| [1] LiteParse docs, OCRia-nano-1 guide | Vendor docs | Install, usage, license, benchmark table | Vendor-reported |
| [2] LlamaIndex launch blog, Nov 23 2026 | Vendor blog | Architecture, use cases, limits, speed | Marketing tone |
| [3] arXiv 2611.38018 (abstract) | Vendor paper | 8.1M parameters, 59.2 vs 55.1 and 52.5, 27.8 pages/s on 16 vCPU | Only the abstract was read, not the full paper |

All three agree on the headline numbers, but they come from the same authors, so they are not independent corroboration.

## Hypotheses tested

- **H1: It is accurate enough for your RAG corpus.** Unresolved. It is supported for clean digital and routine scanned documents, and not supported for handwriting, charts and degraded scans. It needs your own sample.
- **H2: CPU-only is enough.** Supported for OCR, based on the published throughput. The numbers in the table above are extrapolated.
- **H3: The license allows your use.** Unresolved. It depends on whether your use is commercial.

## What remains uncertain

- Independent benchmarks. None found.
- Full license text and the exact terms for commercial use. The model card returned 403.
- Real RAM use, and accuracy on Spanish documents and on your own layouts.
- The full paper (ablations, per-benchmark detail).

## Sources

1. LiteParse docs, "OCRia-nano-1": https://developers.llamaindex.ai/liteparse/guides/ocria-nano/
2. LlamaIndex blog, "Introducing OCRia-nano-1", Nov 23 2026: https://www.llamaindex.ai/blog/introducing-ocria-nano-1
3. Markewich, Suo, "OCRia-nano-1: Fast, Accurate CPU Parsing with 8.1M Parameters", arXiv:2611.38018, Nov 23 2026: https://arxiv.org/abs/2611.38018
4. Model weights and license (not readable by me, 403): https://huggingface.co/llamaindex/OCRia-nano-1
