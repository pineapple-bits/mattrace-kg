from __future__ import annotations
from collections import defaultdict
from typing import Any
from mattrace.kg.store import KnowledgeGraphStore


def detect_conflicts(
    store: KnowledgeGraphStore,
    group_by: str = "formula",
    rel_spread_threshold: float = 0.03,
) -> list[dict[str, Any]]:
    """Detect property spread or cross-method (Exp vs DFT/CALPHAD) discrepancies."""
    rows = store.conn.execute(
        """SELECT m.*, p.quality_score, p.tier, p.doi, p.publication_year, p.venue_name
           FROM measurements m
           JOIN papers p ON m.doc_id = p.doc_id
           WHERE p.is_retracted = 0"""
    ).fetchall()

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        d = dict(r)
        entity = d["canonical_formula"] if group_by == "formula" else d["system_key"]
        buckets[(entity, d["property_name"])].append(d)

    reports: list[dict[str, Any]] = []
    for (entity, prop), items in sorted(buckets.items()):
        if len(items) < 2:
            continue
        vals = [it["value_si"] for it in items]
        vmin, vmax = min(vals), max(vals)
        mean_val = sum(vals) / len(vals)
        rel_spread = abs(vmax - vmin) / abs(mean_val) if mean_val != 0 else 0.0
        methods = sorted({it["method"] for it in items})
        has_method_gap = len(methods) > 1

        if rel_spread < rel_spread_threshold and not has_method_gap:
            continue

        weights = [max(0.05, (it["quality_score"] / 100.0) * it["epistemic_weight"]) for it in items]
        consensus = sum(w * it["value_si"] for w, it in zip(weights, items)) / sum(weights)

        reports.append(
            {
                "entity": entity,
                "group_by": group_by,
                "property_name": prop,
                "unit_si": items[0]["unit_si"],
                "num_records": len(items),
                "min_value": round(vmin, 4),
                "max_value": round(vmax, 4),
                "rel_spread_pct": round(rel_spread * 100.0, 2),
                "weighted_consensus": round(consensus, 4),
                "methods": methods,
                "has_method_gap": has_method_gap,
                "records": items,
            }
        )
    return reports
