from __future__ import annotations
import math
import re
from typing import Any
from mattrace.kg.store import KnowledgeGraphStore

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


def hybrid_query(
    store: KnowledgeGraphStore,
    question: str,
    top_k_records: int = 8,
    top_k_chunks: int = 5,
    alpha_relevance: float = 0.70,
) -> dict[str, Any]:
    """Retrieve quality-weighted structured measurements and supporting text/table chunks."""
    q_toks = _tokens(question)
    q_set = set(q_toks)
    beta_quality = round(1.0 - alpha_relevance, 4)

    # 1. Structured Graph Search over Measurements
    m_rows = store.conn.execute(
        """SELECT m.*, p.title, p.doi, p.publication_year, p.venue_name, p.quality_score, p.tier
           FROM measurements m
           JOIN papers p ON m.doc_id = p.doc_id
           WHERE p.is_retracted = 0"""
    ).fetchall()

    scored_records: list[dict[str, Any]] = []
    for r in m_rows:
        d = dict(r)
        hay = f"{d['material_raw']} {d['canonical_formula']} {d['system_key']} {d['property_name']} {d['processing'] or ''} {d['method']}"
        h_set = set(_tokens(hay))
        overlap = len(q_set & h_set) / max(1, len(q_set))
        qual_norm = min(1.0, max(0.0, d["quality_score"] / 100.0))
        combined = alpha_relevance * overlap + beta_quality * (qual_norm * d["epistemic_weight"])
        if overlap > 0 or not q_set:
            d["retrieval_score"] = round(combined, 4)
            d["lexical_match"] = round(overlap, 4)
            scored_records.append(d)

    scored_records.sort(key=lambda x: x["retrieval_score"], reverse=True)

    # 2. BM25-style + Source-Quality Reranked Chunk Retrieval
    c_rows = store.conn.execute(
        """SELECT c.*, p.title, p.doi, p.publication_year, p.quality_score, p.tier
           FROM chunks c
           JOIN papers p ON c.doc_id = p.doc_id
           WHERE p.is_retracted = 0"""
    ).fetchall()

    docs_tokens = [_tokens(r["text"]) for r in c_rows]
    n_docs = max(1, len(docs_tokens))
    avgdl = sum(len(dt) for dt in docs_tokens) / n_docs or 1.0
    df = {t: sum(1 for dt in docs_tokens if t in dt) for t in q_set}

    raw_bm25: list[float] = []
    for dt in docs_tokens:
        score = 0.0
        dl = len(dt)
        tf_map: dict[str, int] = {}
        for tok in dt:
            tf_map[tok] = tf_map.get(tok, 0) + 1
        for tok in q_set:
            if tok not in tf_map:
                continue
            idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
            tf = tf_map[tok]
            score += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dl / avgdl))
        raw_bm25.append(score)

    max_bm25 = max(raw_bm25) if raw_bm25 and max(raw_bm25) > 0 else 1.0
    scored_chunks: list[dict[str, Any]] = []
    for r, bm in zip(c_rows, raw_bm25):
        if bm <= 0:
            continue
        d = dict(r)
        rel_norm = bm / max_bm25
        qual_norm = min(1.0, max(0.0, d["quality_score"] / 100.0))
        d["retrieval_score"] = round(alpha_relevance * rel_norm + beta_quality * qual_norm, 4)
        d["bm25_norm"] = round(rel_norm, 4)
        scored_chunks.append(d)

    scored_chunks.sort(key=lambda x: x["retrieval_score"], reverse=True)

    return {
        "question": question,
        "records": scored_records[:top_k_records],
        "chunks": scored_chunks[:top_k_chunks],
    }
