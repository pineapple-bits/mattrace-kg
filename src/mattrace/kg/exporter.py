from __future__ import annotations
import csv
import json
import re
from pathlib import Path
from typing import Any, Optional
from mattrace.kg.store import KnowledgeGraphStore


def export_ml_dataset(
    store: KnowledgeGraphStore,
    out_dir: Path,
    min_quality_score: float = 0.0,
    property_filter: Optional[str] = None,
    system_filter: Optional[str] = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sql = """SELECT m.*, p.title, p.doi, p.arxiv_id, p.publication_year, p.venue_name,
                    p.quality_score, p.tier, p.cited_by_count
             FROM measurements m
             JOIN papers p ON m.doc_id = p.doc_id
             WHERE p.is_retracted = 0 AND p.quality_score >= ?"""
    params: list[Any] = [min_quality_score]

    if property_filter:
        sql += " AND m.property_name = ?"
        params.append(property_filter)
    if system_filter:
        sql += " AND m.system_key = ?"
        params.append(system_filter)

    sql += " ORDER BY p.quality_score DESC, m.system_key ASC, m.property_name ASC"
    rows = [dict(r) for r in store.conn.execute(sql, params).fetchall()]

    csv_path = out_dir / "dataset.csv"
    csv_cols = [
        "record_id", "canonical_formula", "system_key", "material_raw", "crystal_phase", "processing",
        "property_name", "value_si", "unit_si", "uncertainty", "method", "epistemic_weight",
        "quality_score", "tier", "doi", "arxiv_id", "publication_year", "doc_id", "page_no", "chunk_id",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    prov_records = []
    papers_seen: dict[str, dict[str, Any]] = {}
    for r in rows:
        papers_seen[r["doc_id"]] = r
        prov_records.append(
            {
                "record_id": r["record_id"],
                "canonical_formula": r["canonical_formula"],
                "property_name": r["property_name"],
                "value_si": r["value_si"],
                "unit_si": r["unit_si"],
                "source": {
                    "doc_id": r["doc_id"],
                    "doi": r["doi"],
                    "arxiv_id": r["arxiv_id"],
                    "quality_score": r["quality_score"],
                    "tier": r["tier"],
                    "page_no": r["page_no"],
                    "section_heading": r["section_heading"],
                    "table_id": r["table_id"],
                    "chunk_id": r["chunk_id"],
                    "bbox": json.loads(r["bbox_json"]) if r["bbox_json"] else None,
                    "verbatim_quote": r["verbatim_quote"],
                    "grounding_score": r["grounding_score"],
                },
            }
        )

    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps({"count": len(prov_records), "records": prov_records}, indent=2), encoding="utf-8")

    bib_lines: list[str] = []
    for doc_id, p in sorted(papers_seen.items()):
        key = re.sub(r"[^A-Za-z0-9_]", "_", doc_id)
        yr = p.get("publication_year") or "2026"
        title = (p.get("title") or doc_id).replace("{", "").replace("}", "")
        venue = p.get("venue_name") or "arXiv"
        doi_line = f"  doi = {{{p['doi']}}},\n" if p.get("doi") else ""
        bib_lines.append(
            f"@article{{{key},\n"
            f"  title = {{{{{title}}}}},\n"
            f"  journal = {{{venue}}},\n"
            f"  year = {{{yr}}},\n"
            f"{doi_line}"
            f"  note = {{MatTrace Quality Score: {p['quality_score']}/100 ({p['tier']})}}\n"
            f"}}\n"
        )

    bib_path = out_dir / "references.bib"
    bib_path.write_text("\n".join(bib_lines), encoding="utf-8")

    return {
        "rows_exported": len(rows),
        "papers_cited": len(papers_seen),
        "csv_path": str(csv_path),
        "provenance_path": str(prov_path),
        "bibtex_path": str(bib_path),
    }
