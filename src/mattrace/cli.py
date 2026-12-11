from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
from mattrace.extract.extractor import ProvenanceExtractor
from mattrace.ingest.parser import ProvenancePDFParser
from mattrace.kg.conflicts import detect_conflicts
from mattrace.kg.exporter import export_ml_dataset
from mattrace.kg.store import KnowledgeGraphStore
from mattrace.models.provenance import ParsedPaper
from mattrace.quality.scorer import OpenAlexQualityScorer
from mattrace.rag.retriever import hybrid_query
from mattrace.ui.server import run_server


def cmd_ingest(args: argparse.Namespace) -> int:
    inp, out = Path(args.input), Path(args.out)
    pdfs = [inp] if inp.is_file() else (sorted(inp.glob("*.pdf")) if inp.is_dir() else [])
    if not pdfs:
        print(f"No PDFs found at {inp}", file=sys.stderr)
        return 1
    parser = ProvenancePDFParser(enable_ocr=args.ocr)
    for pdf in pdfs:
        p = parser.parse_pdf(pdf, out, max_pages=args.max_pages)
        print(f"[OK] {pdf.name} -> {len(p.chunks)} chunks | {len(p.tables)} tables | DOI={p.doi} | arXiv={p.arxiv_id}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    jp = Path(args.parsed_json)
    if not jp.is_file():
        print(f"File not found: {jp}", file=sys.stderr)
        return 1
    p = ParsedPaper.model_validate_json(jp.read_text(encoding="utf-8"))
    print(f"=== {p.doc_id} ===\nPages: {p.num_pages} | DOI: {p.doi} | arXiv: {p.arxiv_id}")
    print(f"Chunks: {len(p.chunks)} | Tables: {len(p.tables)} | MD: {p.markdown_path}\n")
    texts = [c for c in p.chunks if c.element_type == "text"]
    if texts:
        s = texts[min(2, len(texts) - 1)]
        print(f"--- Sample Chunk ({s.chunk_id}) ---\nSection: {s.section_heading} | Page: {s.page_no}")
        print(f"BBox: {s.bbox.model_dump() if s.bbox else None}\nText: {s.text[:260]}...\n")
    if p.tables:
        t0 = p.tables[0]
        print(f"--- Table 1 ({t0.table_id}, {t0.num_rows}x{t0.num_cols}, Page {t0.page_no}) ---")
        print(f"Caption: {t0.caption}\nCSV: {t0.csv_path}")
        print("\n".join(t0.markdown.splitlines()[:10]))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    target = Path(args.target)
    files = [target] if target.is_file() else sorted(target.glob("*/parsed_paper.json"))
    if not files:
        print(f"No parsed_paper.json found in {target}", file=sys.stderr)
        return 1
    scorer = OpenAlexQualityScorer(api_key=args.api_key)
    for jf in files:
        r = scorer.score_and_save(jf)
        print(f"=== Quality Report: {r.doc_id} ===")
        print(f"Title     : {r.title}")
        print(f"Venue     : {r.venue_name} ({r.venue_type}, peer_reviewed={r.is_peer_reviewed})")
        print(f"Year/DOI  : {r.publication_year} | {r.resolved_doi} [{r.lookup_method}]")
        print(f"Score     : {r.quality_score}/100  [{r.tier}]  Retracted={r.is_retracted}\n")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    target = Path(args.target)
    files = [target] if target.is_file() else sorted(target.glob("*/parsed_paper.json"))
    if not files:
        print(f"No parsed_paper.json found in {target}", file=sys.stderr)
        return 1
    ext = ProvenanceExtractor(backend=args.backend, model=args.model, base_url=args.base_url, api_key=args.api_key)
    for jf in files:
        res = ext.extract_paper(jf, allow_retracted=args.allow_retracted, max_chunks=args.max_chunks)
        print(f"=== Extractions: {res.doc_id} [backend={res.extraction_backend}] ===")
        print(f"Candidates: {res.total_candidates} | Grounded={res.grounded_count} | Rejected={res.rejected_ungrounded}\n")
        for m in res.measurements[:12]:
            proc = f" ({m.processing})" if m.processing else ""
            print(f"  [p.{m.page_no}] {m.system_key:14s} | {m.canonical_formula:26s}{proc} | {m.property_name}={m.value_si} {m.unit_si} | {m.method}")
        print()
    return 0


def cmd_build_kg(args: argparse.Namespace) -> int:
    store = KnowledgeGraphStore(Path(args.db))
    stats = store.ingest_directory(Path(args.parsed_dir))
    summary = store.summary()
    store.close()
    print(f"[OK] Built Knowledge Graph at {args.db}")
    print(f"Ingest stats : {stats}")
    print(f"Graph totals : {summary}")
    return 0


def cmd_conflicts(args: argparse.Namespace) -> int:
    store = KnowledgeGraphStore(Path(args.db))
    items = detect_conflicts(store, group_by=args.group_by, rel_spread_threshold=args.threshold)
    store.close()
    if not items:
        print("No property conflicts or cross-method gaps detected above threshold.")
        return 0
    print(f"=== Detected {len(items)} Property Spread / Method Comparisons (group_by={args.group_by}) ===\n")
    for c in items:
        print(f"* {c['entity']} | {c['property_name']} ({c['unit_si']}): range=[{c['min_value']}, {c['max_value']}] "
              f"spread={c['rel_spread_pct']}% | weighted_consensus={c['weighted_consensus']} | methods={c['methods']}")
        for r in c["records"]:
            print(f"    - [{r['doc_id']} p.{r['page_no']}, Q={r['quality_score']}] {r['material_raw']} ({r['processing'] or 'n/a'}): {r['value_si']} {r['unit_si']} [{r['method']}]")
        print()
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    store = KnowledgeGraphStore(Path(args.db))
    res = hybrid_query(store, args.question, top_k_records=args.top_k, top_k_chunks=args.top_k)
    store.close()
    print(f"=== Hybrid RAG Results for: \"{res['question']}\" ===\n")
    print("--- Top Structured Graph Records (Quality-Weighted) ---")
    for r in res["records"]:
        print(f"  [score={r['retrieval_score']} | Q={r['quality_score']}] {r['canonical_formula']} ({r['processing'] or 'n/a'}) "
              f"-> {r['property_name']} = {r['value_si']} {r['unit_si']} [{r['method']}] ({r['doc_id']} p.{r['page_no']})")
    print("\n--- Top Supporting Provenance Chunks ---")
    for ch in res["chunks"]:
        snippet = " ".join(ch["text"].split())[:200]
        print(f"  [score={ch['retrieval_score']} | Q={ch['quality_score']}] {ch['doc_id']} p.{ch['page_no']} ({ch['section_heading']}): {snippet}...")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store = KnowledgeGraphStore(Path(args.db))
    info = export_ml_dataset(
        store, Path(args.out), min_quality_score=args.min_score,
        property_filter=args.property, system_filter=args.system,
    )
    store.close()
    print("[OK] Exported ML Dataset & Audit Trail:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    run_server(Path(args.db), host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(prog="mattrace")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("ingest")
    p1.add_argument("input")
    p1.add_argument("--out", default="data/parsed")
    p1.add_argument("--ocr", action="store_true")
    p1.add_argument("--max-pages", type=int, default=None)
    p1.set_defaults(func=cmd_ingest)

    p2 = sub.add_parser("inspect")
    p2.add_argument("parsed_json")
    p2.set_defaults(func=cmd_inspect)

    p3 = sub.add_parser("score")
    p3.add_argument("target", nargs="?", default="data/parsed")
    p3.add_argument("--api-key", default=None)
    p3.set_defaults(func=cmd_score)

    p4 = sub.add_parser("extract")
    p4.add_argument("target", nargs="?", default="data/parsed")
    p4.add_argument("--backend", choices=["table", "ollama", "openai"], default="table")
    p4.add_argument("--model", default="qwen2.5:7b")
    p4.add_argument("--base-url", default=None)
    p4.add_argument("--api-key", default=None)
    p4.add_argument("--max-chunks", type=int, default=None)
    p4.add_argument("--allow-retracted", action="store_true")
    p4.set_defaults(func=cmd_extract)

    p5 = sub.add_parser("build-kg")
    p5.add_argument("parsed_dir", nargs="?", default="data/parsed")
    p5.add_argument("--db", default="data/kg/mattrace.db")
    p5.set_defaults(func=cmd_build_kg)

    p6 = sub.add_parser("conflicts")
    p6.add_argument("--db", default="data/kg/mattrace.db")
    p6.add_argument("--group-by", choices=["formula", "system"], default="system")
    p6.add_argument("--threshold", type=float, default=0.005)
    p6.set_defaults(func=cmd_conflicts)

    p7 = sub.add_parser("query")
    p7.add_argument("question")
    p7.add_argument("--db", default="data/kg/mattrace.db")
    p7.add_argument("--top-k", type=int, default=5)
    p7.set_defaults(func=cmd_query)

    p8 = sub.add_parser("export")
    p8.add_argument("--db", default="data/kg/mattrace.db")
    p8.add_argument("--out", default="data/exports")
    p8.add_argument("--min-score", type=float, default=0.0)
    p8.add_argument("--property", default=None)
    p8.add_argument("--system", default=None)
    p8.set_defaults(func=cmd_export)

    p9 = sub.add_parser("serve")
    p9.add_argument("--db", default="data/kg/mattrace.db")
    p9.add_argument("--host", default="127.0.0.1")
    p9.add_argument("--port", type=int, default=8765)
    p9.add_argument("--no-browser", action="store_true")
    p9.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
