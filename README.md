# MatTrace-KG

**Provenance-First Scientific Knowledge Graph & Hybrid RAG Engine for Materials Science**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-14%20passed-brightgreen.svg)](tests/)

MatTrace-KG converts raw Materials Science PDFs into **SI-normalized, credibility-ranked, and auditable ML datasets**. Unlike standard LLM PDF wrappers that hallucinate numbers or discard source context, every extracted measurement is locked to its exact **PDF page, section heading, table ID, bounding box (`TOPLEFT`), verbatim quote, and OpenAlex source credibility score**.

![MatTrace-KG Explorer Preview](docs/explorer_preview.png)

---

## Why MatTrace-KG?

Curating quantitative alloy and materials property datasets from literature typically breaks in four places:
1. **Broken multi-column tables** from naive PDF text scrapers.
2. **Hallucinated or unit-mismatched values** (`°C` vs. `K`, `nm` vs. `Å`, unstripped EDX uncertainties like `Fe24.8(8)Co26(1)`).
3. **Zero epistemic filtering**—treating uncited preprints, DFT simulations, experimental measurements, and retracted papers equally.
4. **Lost audit trails**—making it impossible to trace an anomalous ML training point back to the original table cell.

MatTrace-KG enforces strict Pydantic schemas, domain normalization, bibliometric scoring, and a numeric/quote grounding gate at every stage.

---

## Pipeline Architecture

~~~text
Scientific PDFs (arXiv / OpenAlex OA)
   │
   ▼  1. Layout-Aware Ingestion (Docling)
parsed_paper.json + full_document.md + table_*.csv   [Page, Section, TOPLEFT BBox]
   │
   ▼  2. Source Credibility Engine (OpenAlex + arXiv DOI Resolution)
quality_report.json                                  [0–100 Score, Venue IF/h-index, Retraction Gate]
   │
   ▼  3. Schema-Locked Extraction & Domain Normalization (Table / Ollama / OpenAI-Compat)
extractions.json                                     [Canonical Formula, SI Units, Verbatim Grounding Gate]
   │
   ▼  4. Relational Knowledge Graph, Conflict Detector & Hybrid RAG (SQLite)
mattrace.db ──► Cross-Paper Spreads & Weighted Consensus
            ──► Quality-Reranked Hybrid Search (0.70 BM25/Graph + 0.30 Quality)
            ──► Local Verification UI (`mattrace serve`) & CSV / provenance.json / BibTeX Export
~~~

---

## Corpus Benchmark Results

Measured end-to-end on an open-access **High-Entropy Alloy & Magnetic Properties** literature corpus (`scripts/harvest_150.py`):

| Pipeline Metric | Measured Value |
| :--- | :--- |
| Indexed Literature Corpus | **87 active papers** (0 retracted quarantined) |
| Parsed Layout Elements | **11,593 provenance chunks** · **217 structured tables** |
| Canonical Material Nodes | **475** normalized atomic-fraction compositions |
| Grounded Property Records | **4,474** verified SI records (0/10,240 ungrounded blocked) |
| Hallucination / Ungrounded Rate | **0.0%** (100% numeric & verbatim quote pass rate) |
| Cross-Paper / Method Spreads | **440** system-property groups flagged with weighted consensus |
| Exported ML Artifacts | `dataset.csv`, `provenance.json`, `references.bib` (samples in [`examples/`](examples/)) |

---

## Core Capabilities

* **Cell- & Chunk-Level Provenance (`mattrace ingest`):** Uses **Docling** to preserve reading order, active section headings, structured DataFrame tables, DOI/arXiv identifiers, and normalized `TOPLEFT` bounding boxes.
* **Transparent 0–100 Source Quality Engine (`mattrace score`):** Resolves arXiv preprints to published journal DOIs, queries **OpenAlex** for publication type, venue `2yr_mean_citedness` / `h_index`, and citation velocity, and auto-quarantines retracted papers (`score = 0`).
* **Domain Normalization & Grounding Gate (`mattrace extract`):**
  * Strips parenthetical experimental uncertainties (e.g., `Fe24.8(8)Co26(1)Ni25.2(5)Pd24(1)` → `Co0.26Fe0.248Ni0.252Pd0.24`, system `Co-Fe-Ni-Pd`).
  * Converts units to SI (`°C → K`, `nm → Å`, `MPa → GPa`) and assigns epistemic method weights (`Experimental=1.00`, `DFT=0.85`, `CALPHAD=0.80`, `ML=0.65`).
  * Rejects any candidate whose number or verbatim quote fails verification against the source chunk.
  * Supports offline deterministic table parsing (`--backend table`), local LLMs (`--backend ollama`), and OpenAI-compatible APIs (`--backend openai`) with automatic HTTP `429` backoff.
* **Conflict Detection & Hybrid RAG (`build-kg`, `conflicts`, `query`):** Flags cross-paper or Experimental-vs-DFT spreads and computes a quality- and epistemic-weighted consensus value.
* **Local Verification Explorer (`mattrace serve`):** Zero-dependency web UI with paginated filtering, a side **Provenance Inspector** (verbatim quote, bounding box, DOI link), conflict views, and one-click `CSV` / `provenance.json` / `BibTeX` export.

---

## Quickstart

### 1. Install

~~~bash
git clone https://github.com/pineapple-bits/mattrace-kg.git
cd mattrace-kg

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -U pip
pip install -e ".[dev]"
~~~

### 2. Run the End-to-End Pipeline

~~~bash
# Download an open-access high-entropy alloy paper from arXiv
python scripts/fetch_sample_pdf.py

# 1. Parse PDFs with layout & bounding-box provenance
mattrace ingest data/raw_pdfs --out data/parsed

# 2. Score paper credibility & check retractions via OpenAlex
mattrace score data/parsed

# 3. Extract & ground quantitative records (table, ollama, or openai)
mattrace extract data/parsed --backend table

# 4. Build the SQLite Knowledge Graph
mattrace build-kg data/parsed --db data/kg/mattrace.db

# 5. Inspect cross-paper spreads, query hybrid RAG, and export ML artifacts
mattrace conflicts --db data/kg/mattrace.db --group-by system
mattrace query "Curie temperature of FeCoNiPd" --db data/kg/mattrace.db
mattrace export --db data/kg/mattrace.db --out data/exports

# 6. Launch the interactive local Verification Explorer (http://127.0.0.1:8765)
mattrace serve --db data/kg/mattrace.db
~~~

### 3. Batch Harvest a Multi-Paper Corpus (Resumable)

~~~bash
python scripts/harvest_150.py --count 150 --stage download
python scripts/harvest_150.py --count 150 --stage ingest
python scripts/harvest_150.py --count 150 --stage score
python scripts/harvest_150.py --count 150 --stage extract --backend table
python scripts/harvest_150.py --count 150 --stage kg
~~~

### 4. Run Test Suite

~~~bash
pytest -v
~~~

---

## Repository Structure

~~~text
mattrace-kg/
├── src/mattrace/
│   ├── models/          # Strict Pydantic schemas (provenance, quality, extraction)
│   ├── ingest/          # Docling PDF parser & DOI/arXiv identifier resolution
│   ├── quality/         # OpenAlex 0–100 scorer & retraction quarantine
│   ├── extract/         # Formula/unit normalizer, grounding gate & table/LLM extractors
│   ├── kg/              # SQLite property graph, conflict detector & CSV/JSON/BibTeX exporter
│   ├── rag/             # Quality-reranked hybrid graph + BM25 retriever
│   ├── ui/              # Local HTTP server & Provenance Explorer UI
│   └── cli.py           # Unified `mattrace` CLI entrypoint
├── scripts/             # Sample fetcher, batch benchmark & resumable 150-paper harvester
├── examples/            # Sample exported dataset.csv, provenance.json & references.bib
├── tests/               # Unit & integration tests across all 5 pipeline stages
└── pyproject.toml
~~~

---

## License

MIT License — see [LICENSE](LICENSE) for details.
