# DocIntel-Lite

**On-prem document intelligence for financial documents, running entirely on CPU.**
OCR for scanned files, a lightweight **GraphRAG** index, **quantized open-source LLMs**
through llama.cpp, web data collection with **BeautifulSoup / Selenium**, cleaning with
**Polars**, and forecasting with **TimesFM / TabPFN** checked against a baseline.

Built for environments where data cannot leave the building and there is no GPU,
like bank risk and treasury teams.

```
PDF / image ──► OCR or text layer ──► chunks ──► entity graph + TF-IDF ──► RRF fusion ──► quantized LLM (CPU) ──► cited answer
web page ──► BS4 / Selenium ──► Polars cleaning ──► TimesFM / TabPFN vs seasonal-naive backtest
invoices ──► PySpark medallion (Delta on Databricks) ──► Delta → BigQuery migration ──► parity checks, MERGE, PII masking, lineage
```

## Features

| Area | What it does | Code |
|---|---|---|
| **OCR & document intelligence** | Keeps the text layer of digital PDFs; renders scanned pages and runs Tesseract on them. Every page records its source, page number, and method. | `docintel/ocr.py` |
| **GraphRAG** | Extracts entities (organisations, people, money, %, dates), links entities that share a chunk, finds communities, and fuses graph search with TF-IDF using Reciprocal Rank Fusion. Answers multi-hop questions that keyword search misses. | `docintel/graphrag.py` |
| **Quantized CPU LLMs** | Loads GGUF models with llama.cpp (`n_gpu_layers=0`), grounded prompts with citations and a "Not found" fallback. | `docintel/llm.py` |
| **Quantization benchmark** | Compares Q4 / Q8 / F16 builds of the same model on file size, load time, memory, tokens/sec, and accuracy. | `docintel/quant_bench.py` |
| **Web data** | robots.txt-aware HTTP fetch, headless Selenium for JavaScript tables, BeautifulSoup table parsing. | `docintel/scrape.py` |
| **Polars cleaning** | Parses ₹ / % / (negative) numbers and mixed date formats, de-duplicates, sorts, forward-fills. | `docintel/clean.py` |
| **Lakehouse (Databricks)** | PySpark bronze → silver → gold job writing Delta tables in Unity Catalog, with a typed data contract, a quarantine table for failed rules, and de-duplication to the latest record. Deploys as a Databricks Asset Bundle. | `docintel/lakehouse/medallion.py`, `databricks/` |
| **Delta → BigQuery migration** | Pins a Delta version, maps the schema, creates a partitioned and clustered BigQuery table, stages Parquet, loads, and keeps it current with watermark-based `MERGE`. 35 parity checks per load. Databricks SQL is translated to BigQuery SQL with sqlglot. See [docs/LAKEHOUSE_MIGRATION.md](docs/LAKEHOUSE_MIGRATION.md). | `docintel/lakehouse/migrate.py`, `validate.py`, `sql_translate.py` |
| **Data governance** | Detects PII columns (email, phone, PAN, Aadhaar), plans policy tags, builds a hashed masked view and a row access policy, and writes an OpenLineage-style lineage event. | `docintel/lakehouse/governance.py` |
| **Foundation-model forecasting** | TimesFM (zero-shot) and TabPFN (on lag features), backtested with a rolling origin against seasonal-naive. | `docintel/forecast.py` |

## Design decisions

**Why GraphRAG alongside TF-IDF.** A question like *"What did the HDFC Bank officer warn
about?"* shares no keywords with *"Anita Rao flagged rising credit losses…"*. The graph links
*HDFC Bank → Anita Rao* (they appear together in another chunk), so graph search finds the
answer that lexical search cannot. RRF combines both without tuning score scales.
This exact case is a unit test (`test_graph_search_finds_multi_hop_answer_that_lexical_misses`).

**Why quantization.** A 4-bit model is about a quarter of the size of its 16-bit version and
fits in ordinary server RAM, so it can run on CPU inside a secure network. The benchmark
measures what that costs in accuracy instead of assuming it.

**Why always a baseline.** Foundation models are only worth deploying if they beat a simple
seasonal-naive forecast on the same backtest windows, so `compare()` reports the improvement
over the baseline for every model.

**Where a fact belongs: graph, index, or prompt.**
* *Entity graph*: stable facts about **who and what is connected** (a bank and its risk officer, a board and a bond issue). These answer multi-hop questions.
* *Retrieval index (chunks)*: the **full wording and numbers** with page citations, because answers must quote the source.
* *Prompt*: only **rules that apply to every question** (answer from sources, cite them, say "Not found" otherwise). Facts never go in the prompt, so they stay auditable.

**Offline by design.** Entity extraction is rule-based, retrieval is TF-IDF plus graph, and the
LLM runs locally, so the whole pipeline works without internet access.

## Quick start

```bash
sudo apt-get install tesseract-ocr poppler-utils     # macOS: brew install tesseract poppler
pip install -r requirements.txt
pytest -q                                            # 21 tests, includes real OCR

# 1. Ingest a digital and a scanned PDF
python -m docintel.cli ingest data/sample_digital.pdf data/sample_scanned.pdf
# -> {"pages": 2, "by_method": {"text-layer": 1, "ocr": 1}, ...}

# 2. Ask with a quantized model on CPU
pip install -r requirements-models.txt
mkdir -p models   # download a GGUF build, e.g. Qwen2.5-1.5B-Instruct Q4_K_M, from Hugging Face
python -m docintel.cli ask "What coupon did the bond carry?" --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf

# 3. Benchmark quantization levels
python scripts/run_quant_bench.py models/qwen2.5-1.5b-instruct-q4_k_m.gguf:Q4_K_M \
                                  models/qwen2.5-1.5b-instruct-q8_0.gguf:Q8_0

# 4. Scrape a table, clean it with Polars, forecast
python -m docintel.cli scrape <url-of-a-public-table> --date-col Date --value-cols Value --out series.csv
python -m docintel.cli forecast series.csv --column Value --models tabpfn timesfm
```

## Results

Fill these in after running on your machine.

| Model | Quant | File (MB) | RAM growth (MB) | Tokens/s | Accuracy |
|---|---|---|---|---|---|
| | Q4_K_M | | | | |
| | Q8_0 | | | | |

| Forecast model | MAE | Improvement vs seasonal-naive |
|---|---|---|
| seasonal_naive | | — |
| TabPFN | | |
| TimesFM | | |

## Limitations and next steps

* Rule-based entity extraction misses entities written in lower case; an LLM extractor would improve recall.
* TF-IDF is a simple lexical retriever; adding dense embeddings (e.g. a small CPU embedding model) would help paraphrased questions.
* The TimesFM wrapper targets the 1.x API; newer versions changed the interface.
* OCR quality depends on scan resolution; deskewing and table-aware OCR would help with complex statements.
