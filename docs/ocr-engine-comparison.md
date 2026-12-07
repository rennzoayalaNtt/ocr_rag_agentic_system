# Executive Summary: OCR engine options for a small-business OCR + RAG system

- **As of:** 6 Dec 2026 (sources dated Sep-Dec 2026)
- **Scope:** Engines that can feed a RAG pipeline from a folder of documents, with low hardware needs (no GPU). Local engines are compared with pay-per-page cloud APIs. Spanish-language business documents are assumed (invoices, contracts, reports, scans).
- **Bottom line:** For a small business with no GPU there are two strong local options: **LiteParse + OCRia-nano-1** and **Indra OCR / Marker (fast mode)**. They are close on speed and on published accuracy, and **the licenses decide the choice**. If the business is under USD 5M in funding/revenue, Indra/Marker is free for commercial use. OCRia-nano-1 is "personal and research" only unless you contact LlamaIndex. The fully permissive options (PaddleOCR, Docling, Tesseract) read text or structure noticeably worse, or run far slower on CPU. A cloud API is the cheapest way to cover the hard pages.
- **Confidence:** Medium-low on the ranking. Every accuracy number comes from a vendor that also sells or promotes a competing product, and each vendor leads on its own benchmark. A pilot on your own documents is required before choosing.

## Key findings

1. **Vendors win on their own benchmarks.** LlamaIndex (OCRia-nano-1) reports 59.2 on its own ParseBench-2, ahead of Indra 55.1 and Marker 52.5 [1]. Datalab (Indra/Marker) reports Indra 1.2.0 at 78.9 and Marker fast at 78.6 on its own OmniParseBench, ahead of OCRia-nano-1's 74.8 as reported by LlamaIndex [1][3][4]. These are different benchmarks, different versions and different hardware, so they cannot be merged into one ranking.
2. **The LlamaIndex comparison used an older Indra.** The paper tested Indra 1.1.2, which Datalab's own table puts at 71.4 on OmniParseBench against 78.9 for the newer 1.2.0 with math [1][3]. Indra 1.2.0 is slower than 1.1.2 (13.2 vs 17.3 pages/s at 16 cores, with math on) [3].
3. **License is the practical filter for a business.**
   - OCRia-nano-1: modified OpenRAIL-M, "personal and research use"; commercial use needs LlamaIndex (see `ocria-nano-1-feasibility.md`).
   - Indra and Marker: code is Apache-2.0, weights are modified OpenRAIL-M, "free for research, personal use, and startups under $5M funding/revenue", and the weights cannot be used competitively with Datalab's API [3][4].
   - PaddleOCR (Apache-2.0), LiteParse (Apache-2.0) and Docling (MIT code; "for individual model usage, refer to the model licenses") are the most permissive [5][6][7].
4. **Windows support differs.** Indra is stated as tested on Linux (x86_64, aarch64) and macOS (Apple silicon) only, so on Windows it would need WSL or Docker [3]. LiteParse lists Linux, macOS and Windows [6]. Docling lists macOS, Linux and Windows [7]. PaddleOCR lists linux, win, mac [5]. Marker requires PyTorch [4].
5. **Structure matters more than the OCR model.** In the OCRia-nano-1 ablations, the table and layout model added far more than larger OCR models: OCR models 2-9x larger recovered at most 0.9 points [1]. Plain OCR engines (Tesseract, PP-OCR) return text lines only and score 0 on table tests in Datalab's runs [4].
6. **Heavy pipelines are impractical on CPU.** PaddleOCR PP-StructureV3 takes about 41 s per page in Datalab's run and is at most 0.18 pages/s even at 32 cores [3]. Docling is reported at 1.4-2.1 pages/s [4].
7. **GPU/VLM models are far more accurate but not for a no-GPU shop.** OCRia-1 scores 87.0 on ParseBench-2 and Chandra 2 78.9, against 59.2 for OCRia-nano-1 [1]. They need a GPU, or a paid API.
8. **Cloud is cheap at small-business volumes** (see the cost table). Free tiers cover small volumes entirely.

## Decision implications

- **Under USD 5M funding/revenue and Linux/macOS/WSL is acceptable:** start with Indra/Marker fast mode.
- **Windows-only, or you want the LiteParse tooling (batch, `is-complex` routing, multi-format):** LiteParse + OCRia-nano-1, but only after you have a commercial license or confirm the use is outside "personal and research".
- **License must be unrestricted with no negotiation:** LiteParse + Tesseract or PaddleOCR (Apache-2.0), accepting weaker table and layout output; add a cloud API for pages that matter.
- **Hybrid is probably best:** route pages by difficulty. Digital PDFs use the text layer (LiteParse reads text at about 2-5 ms/page [6]). Scans go to a local OCR. Hard pages (complex tables, handwriting, poor scans) go to a cloud API.

## Research question and method

Which OCR/parsing engines are realistic for a small business with no GPU, how do they compare on accuracy, speed, license and platform, and what do cloud alternatives cost? I read the primary pages: the OCRia-nano-1 paper (HTML), the ParseBench-2 post, the GitHub READMEs of Indra, Marker, PaddleOCR, Docling and LiteParse, and the AWS, Azure and LlamaIndex pricing pages.

**Limits.** The web search tool failed (TLS timeouts), so I could only fetch pages whose URLs I already had. Not covered or not verified: EasyOCR, docTR, RapidOCR (only seen as a LiteParse OCR server), standalone Surya, MinerU and Chandra licenses, Google Document AI, Mistral OCR pricing, Azure per-page prices (the pricing page rendered blank values), Tesseract's license text, and any published RAM figures for any engine.

## Evidence and source comparison

### Local CPU engines

| Engine | License (code / weights) | Reported accuracy | Reported CPU speed | Structure output | Platform |
|---|---|---|---|---|---|
| LiteParse + OCRia-nano-1 [1][6] | Apache-2.0 / modified OpenRAIL-M, personal and research | ParseBench-2 59.2; OmniParseBench 74.8; olmOCR-bench 60.9 (LlamaIndex runs) | 426 ms/page/core; 27.8 pages/s at 16 vCPU | Markdown, JSON, tables, layout | Linux, macOS, Windows, WASM |
| Indra OCR 1.2.0 [3] | Apache-2.0 / modified OpenRAIL-M, free under USD 5M | OmniParseBench 78.9 with math, 71.6 without (Datalab runs); ParseBench-2 55.1 for v1.1.2 (LlamaIndex run) | 4 cores 3.8-4.8 pages/s; 8 cores 7.2-9.2; 16 cores 13.2-17.3 (OCR forced on every page) | Markdown, JSON with boxes, tables (HTML), layout | Linux, macOS (Apple silicon); no Windows listed |
| Marker fast [4] | Apache-2.0 / modified OpenRAIL-M, free under USD 5M | OmniParseBench 78.6 (Datalab run); ParseBench-2 52.5 for v2.2.0 (LlamaIndex run) | 23.6 pages/s (Datalab); 24.7 (LlamaIndex, 16 vCPU) | Markdown, JSON, HTML, chunks (good for RAG); also DOCX, PPTX, XLSX, HTML, EPUB | Needs PyTorch; GPU modes optional |
| PaddleOCR PP-OCRv6 [5] | Apache-2.0 | Text only: BHL CER 0.034 for the medium model [1] | 1.5M / 7.7M / 34.5M parameter tiers; 5.2x CPU speedup with OpenVINO | Text lines and boxes only; no Markdown | Linux, Windows, macOS |
| PaddleOCR PP-StructureV3 [3][5] | Apache-2.0 | OmniParseBench 58.4 | At most 0.18 pages/s at 32 cores | Markdown, JSON | Same |
| Docling [4][7] | MIT code; model licenses vary | OmniParseBench 67.5 (Datalab run) | 1.4-2.1 pages/s (core count not stated) | Markdown, HTML, lossless JSON; many input formats (DOCX, PPTX, XLSX, HTML, email); LangChain/LlamaIndex integrations | macOS, Linux, Windows |
| LiteParse + Tesseract [1][6] | Apache-2.0 (Tesseract license not checked) | ParseBench-2 48.7; OmniParseBench 42.3 (LlamaIndex) vs 14.0 (Datalab) | 14.2 pages/s at 16 vCPU | Markdown by heuristics; no learned tables | All |

Note the 14.0 vs 42.3 gap for the same LiteParse + Tesseract: the two vendors configured it differently. This is further evidence that the vendor numbers are not comparable across reports.

### Cloud APIs

| Service | Price (list) | Free tier | Data residency / compliance | Accuracy (vendor-run) |
|---|---|---|---|---|
| AWS Textract [8] | Text only USD 0.0015/page (first 1M, US West); tables USD 0.015/page; forms USD 0.05/page | 3 months: 1,000 text pages, 100 table/form pages | EU pricing and regions not verified | Not in the papers read |
| Azure Document Intelligence [9] | Not readable on the page fetched | 500 pages/month free | Many regions listed incl. West Europe, Spain Central | Layout 66.8 on ParseBench-2 [1]; 83.0 on OmniParseBench [4] |
| LlamaParse [10] | 1 credit/page (Fast) to 25 (Agentic Plus); USD 1.50 per 1,000 credits | 10,000 credits/month | EU region and DPA, SOC 2 Type II | Cost-effective 84.6, Agentic 86.0 on ParseBench-2 (vendor's own benchmark) [2] |
| Datalab API [3][4] | Not verified | About 5,000 pages/month (work email) | Opt-in zero data retention, SOC 2 Type 2 | Own models, 92-94 on OmniParseBench [4] |
| Mistral OCR 4.1 | Not verified | Not verified | Not verified | 69.3 on ParseBench-2 [1] |

**Illustrative monthly cost for 10,000 pages** (my arithmetic from the list prices above):

| Option | Cost |
|---|---|
| AWS Textract, text only | USD 15 |
| AWS Textract, with tables | USD 150 |
| LlamaParse Fast (1 credit/page) | USD 0 (inside the 10,000 free credits) |
| LlamaParse Cost-effective (3 credits) | USD 30 |
| LlamaParse Agentic (10 credits) | USD 135 |
| LlamaParse Agentic Plus (25 credits) | USD 360 |

### Hardware sizing (local)

Estimated time for 10,000 pages on an 8-core machine, from the published throughput. These are extrapolations (linear scaling assumed), and they use different test pages and settings per engine:

| Engine | Pages/s at 8 cores (est.) | 10,000 pages |
|---|---|---|
| LiteParse + OCRia-nano-1 | ~14 | ~12 min |
| Indra 1.2.0 (OCR on every page) | 7.2-9.2 (published) | ~18-23 min |
| LiteParse + Tesseract | ~7 | ~23 min |
| Docling | 1.4-2.1 (cores not stated) | ~1.5-2 h |
| PaddleOCR PP-StructureV3 | at most 0.044 | more than 60 h |

No source publishes RAM needs. Model downloads are small (60-75 MB for OCRia-nano-1, about 114 MB for Indra with math [1][3]). Plan 8 cores and 16 GB as a starting point and measure it.

## Hypotheses tested

- **H1: One local CPU engine is clearly the best.** Not supported. The two leaders trade places depending on which vendor's benchmark you read. Verdict: unresolved; needs your own sample. Confidence: medium.
- **H2: The permissive licenses (Apache/MIT) give acceptable quality for RAG.** Partly supported. Text-only OCR (Tesseract, PP-OCR) is fine for plain prose, but table and layout scores are 0 without a structure model [3][4]. Docling gives structure but is slow on CPU. Confidence: medium.
- **H3: A small business can avoid GPU and still handle all its documents.** Partly supported. CPU engines handle clean digital and routine scanned documents. Handwriting, degraded scans, complex tables and charts remain weak (Indra: degraded scans 29.5% on OmniParseBench; OCRia-nano-1: charts 3.1 on ParseBench-2) [1][3], so a cloud fallback is needed for those pages. Confidence: medium-high.
- **H4: Cloud is too expensive for a small business.** Not supported. At 10,000 pages/month the list prices range from USD 0 to about USD 360 depending on the tier. Confidence: medium (Azure and Mistral prices unverified).

## What remains uncertain

- Accuracy on **Spanish** documents. Indra states Spanish is not affected by its diacritic weakness [3]. PP-OCRv6 covers 46 Latin-script languages [5]. OCRia-nano-1 uses a Latin recognizer, but I found no Spanish-specific numbers.
- Independent benchmarks. None found.
- Whether Indra/Marker run acceptably on Windows without WSL.
- Exact commercial terms: OCRia-nano-1's license text, and whether "startups under USD 5M funding/revenue" covers the user's business.
- RAM use and real throughput on small hardware.

## Sources

1. Markewich, Suo. "OCRia-nano-1: Fast, Accurate CPU Parsing with 8.1M Parameters", arXiv:2611.38018, 23 Nov 2026. https://arxiv.org/html/2611.38018
2. LlamaIndex. "Introducing ParseBench-2", 12 Nov 2026. https://www.llamaindex.ai/blog/introducing-parsebench-v2
3. Datalab. Indra OCR README (v1.2.0). https://github.com/datalab-to/indra
4. Datalab. Marker README. https://github.com/datalab-to/marker
5. PaddlePaddle. PaddleOCR README. https://github.com/PaddlePaddle/PaddleOCR
6. LlamaIndex. LiteParse README. https://github.com/run-llama/liteparse
7. Docling project. Docling README. https://github.com/docling-project/docling
8. AWS. Amazon Textract pricing. https://aws.amazon.com/textract/pricing/
9. Microsoft. Azure Document Intelligence pricing. https://azure.microsoft.com/en-us/pricing/details/ai-document-intelligence/
10. LlamaIndex. LlamaParse pricing. https://www.llamaindex.ai/pricing
