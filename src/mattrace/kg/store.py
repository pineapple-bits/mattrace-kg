from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from mattrace.models.extraction import PaperExtractions
from mattrace.models.provenance import ParsedPaper
from mattrace.models.quality import SourceQualityReport

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS papers (
    doc_id TEXT PRIMARY KEY,
    title TEXT,
    doi TEXT,
    arxiv_id TEXT,
    publication_year INTEGER,
    venue_name TEXT,
    is_peer_reviewed INTEGER NOT NULL DEFAULT 0,
    is_retracted INTEGER NOT NULL DEFAULT 0,
    cited_by_count INTEGER NOT NULL DEFAULT 0,
    quality_score REAL NOT NULL DEFAULT 10.0,
    tier TEXT NOT NULL DEFAULT 'C_PREPRINT_OR_LOW'
);

CREATE TABLE IF NOT EXISTS materials (
    canonical_formula TEXT PRIMARY KEY,
    system_key TEXT NOT NULL,
    elements_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES papers(doc_id) ON DELETE CASCADE,
    element_type TEXT NOT NULL,
    section_heading TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    table_id TEXT,
    bbox_json TEXT,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measurements (
    record_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES papers(doc_id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    canonical_formula TEXT NOT NULL REFERENCES materials(canonical_formula),
    system_key TEXT NOT NULL,
    material_raw TEXT NOT NULL,
    crystal_phase TEXT,
    processing TEXT,
    property_name TEXT NOT NULL,
    value_raw REAL NOT NULL,
    unit_raw TEXT NOT NULL,
    value_si REAL NOT NULL,
    unit_si TEXT NOT NULL,
    uncertainty TEXT,
    method TEXT NOT NULL,
    epistemic_weight REAL NOT NULL,
    page_no INTEGER NOT NULL,
    section_heading TEXT NOT NULL,
    table_id TEXT,
    bbox_json TEXT,
    verbatim_quote TEXT NOT NULL,
    grounding_score REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_meas_prop ON measurements(property_name);
CREATE INDEX IF NOT EXISTS idx_meas_sys ON measurements(system_key);
CREATE INDEX IF NOT EXISTS idx_meas_formula ON measurements(canonical_formula);
"""


class KnowledgeGraphStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def ingest_directory(self, parsed_root: Path) -> dict[str, int]:
        stats = {"papers_loaded": 0, "papers_quarantined": 0, "chunks_loaded": 0, "measurements_loaded": 0}
        for p_file in sorted(Path(parsed_root).glob("*/parsed_paper.json")):
            doc_dir = p_file.parent
            q_file = doc_dir / "quality_report.json"
            e_file = doc_dir / "extractions.json"

            paper = ParsedPaper.model_validate_json(p_file.read_text(encoding="utf-8"))
            q_rep: Optional[SourceQualityReport] = (
                SourceQualityReport.model_validate_json(q_file.read_text(encoding="utf-8")) if q_file.is_file() else None
            )
            ext: Optional[PaperExtractions] = (
                PaperExtractions.model_validate_json(e_file.read_text(encoding="utf-8")) if e_file.is_file() else None
            )

            is_retracted = bool(q_rep.is_retracted) if q_rep else False
            self.conn.execute("DELETE FROM papers WHERE doc_id = ?", (paper.doc_id,))
            self.conn.execute(
                """INSERT INTO papers (doc_id, title, doi, arxiv_id, publication_year, venue_name,
                   is_peer_reviewed, is_retracted, cited_by_count, quality_score, tier)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    paper.doc_id,
                    q_rep.title if q_rep else paper.doc_id,
                    (q_rep.resolved_doi if q_rep else None) or paper.doi,
                    paper.arxiv_id,
                    q_rep.publication_year if q_rep else None,
                    q_rep.venue_name if q_rep else None,
                    int(q_rep.is_peer_reviewed) if q_rep else 0,
                    int(is_retracted),
                    q_rep.cited_by_count if q_rep else 0,
                    q_rep.quality_score if q_rep else 10.0,
                    q_rep.tier if q_rep else "C_PREPRINT_OR_LOW",
                ),
            )

            if is_retracted:
                stats["papers_quarantined"] += 1
                self.conn.commit()
                continue

            stats["papers_loaded"] += 1
            for ch in paper.chunks:
                self.conn.execute(
                    """INSERT INTO chunks (chunk_id, doc_id, element_type, section_heading, page_no, table_id, bbox_json, text)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        ch.chunk_id, paper.doc_id, ch.element_type, ch.section_heading,
                        ch.page_no, ch.table_id, ch.bbox.model_dump_json() if ch.bbox else None, ch.text,
                    ),
                )
                stats["chunks_loaded"] += 1

            if ext:
                for m in ext.measurements:
                    if not m.is_grounded:
                        continue
                    self.conn.execute(
                        "INSERT OR IGNORE INTO materials (canonical_formula, system_key, elements_json) VALUES (?, ?, ?)",
                        (m.canonical_formula, m.system_key, json.dumps(m.elements)),
                    )
                    self.conn.execute(
                        """INSERT INTO measurements (
                            record_id, doc_id, chunk_id, canonical_formula, system_key, material_raw,
                            crystal_phase, processing, property_name, value_raw, unit_raw, value_si, unit_si,
                            uncertainty, method, epistemic_weight, page_no, section_heading, table_id, bbox_json,
                            verbatim_quote, grounding_score
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            m.record_id, m.doc_id, m.chunk_id, m.canonical_formula, m.system_key, m.material_raw,
                            m.crystal_phase, m.processing, m.property_name, m.value_raw, m.unit_raw, m.value_si, m.unit_si,
                            m.uncertainty, m.method, m.epistemic_weight, m.page_no, m.section_heading, m.table_id,
                            m.bbox.model_dump_json() if m.bbox else None, m.verbatim_quote, m.grounding_score,
                        ),
                    )
                    stats["measurements_loaded"] += 1

        self.conn.commit()
        return stats

    def summary(self) -> dict[str, int]:
        cur = self.conn.cursor()
        return {
            "active_papers": cur.execute("SELECT COUNT(*) FROM papers WHERE is_retracted = 0").fetchone()[0],
            "quarantined_papers": cur.execute("SELECT COUNT(*) FROM papers WHERE is_retracted = 1").fetchone()[0],
            "materials": cur.execute("SELECT COUNT(*) FROM materials").fetchone()[0],
            "measurements": cur.execute("SELECT COUNT(*) FROM measurements").fetchone()[0],
            "chunks": cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        }
