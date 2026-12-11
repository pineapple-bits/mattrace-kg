from pathlib import Path
from mattrace.kg.conflicts import detect_conflicts
from mattrace.kg.exporter import export_ml_dataset
from mattrace.kg.store import KnowledgeGraphStore
from mattrace.models.extraction import PaperExtractions, VerifiedMeasurement
from mattrace.models.provenance import EvidenceChunk, ParsedPaper
from mattrace.models.quality import QualityBreakdown, SourceQualityReport
from mattrace.rag.retriever import hybrid_query


def _seed_doc(root: Path, doc_id: str, score: float, val: float, method: str, retracted: bool = False) -> None:
    d = root / doc_id
    d.mkdir(parents=True, exist_ok=True)
    md = d / "full_document.md"
    md.write_text(f"FeCoNiPd Curie temperature is {val} K.", encoding="utf-8")

    paper = ParsedPaper(
        doc_id=doc_id, source_pdf=f"{doc_id}.pdf", doi=f"10.1000/{doc_id}",
        num_pages=1, markdown_path=str(md),
        chunks=[EvidenceChunk(
            chunk_id=f"{doc_id}_c1", doc_id=doc_id, element_type="text",
            section_heading="Results", page_no=1, text=f"FeCoNiPd Curie temperature is {val} K.", char_count=35,
        )],
    )
    (d / "parsed_paper.json").write_text(paper.model_dump_json(), encoding="utf-8")

    qual = SourceQualityReport(
        doc_id=doc_id, resolved_doi=f"10.1000/{doc_id}", title=f"Paper {doc_id}",
        publication_year=2025, venue_name="Acta Materialia" if score > 70 else "Unverified Preprint",
        is_peer_reviewed=(score > 70), is_retracted=retracted, quality_score=0.0 if retracted else score,
        tier="QUARANTINED_RETRACTED" if retracted else ("A_HIGH" if score >= 72 else "C_PREPRINT_OR_LOW"),
        breakdown=QualityBreakdown(publication_status_pts=10, venue_impact_pts=0, citation_velocity_pts=0, metadata_openness_pts=0),
        lookup_method="test",
    )
    (d / "quality_report.json").write_text(qual.model_dump_json(), encoding="utf-8")

    ext = PaperExtractions(
        doc_id=doc_id, source_quality_score=qual.quality_score, source_tier=qual.tier,
        quarantined=retracted, extraction_backend="test", total_candidates=1, grounded_count=1,
        measurements=[VerifiedMeasurement(
            record_id=f"{doc_id}_r1", doc_id=doc_id, chunk_id=f"{doc_id}_c1", page_no=1,
            section_heading="Results", material_raw="FeCoNiPd", canonical_formula="Co0.25Fe0.25Ni0.25Pd0.25",
            system_key="Co-Fe-Ni-Pd", elements=["Co", "Fe", "Ni", "Pd"],
            property_name="curie_temperature", value_raw=val, unit_raw="K", value_si=val, unit_si="K",
            method=method, epistemic_weight=1.0 if method == "Experimental" else 0.85,
            verbatim_quote=f"FeCoNiPd Curie temperature is {val} K.", grounding_score=1.0,
            is_grounded=True, extraction_backend="test",
        )],
    )
    (d / "extractions.json").write_text(ext.model_dump_json(), encoding="utf-8")


def test_kg_conflicts_rag_and_export(tmp_path: Path):
    parsed = tmp_path / "parsed"
    _seed_doc(parsed, "high_exp", score=88.0, val=950.0, method="Experimental")
    _seed_doc(parsed, "low_dft", score=25.0, val=1040.0, method="DFT")
    _seed_doc(parsed, "bad_retracted", score=95.0, val=1500.0, method="Experimental", retracted=True)

    store = KnowledgeGraphStore(tmp_path / "test.db")
    stats = store.ingest_directory(parsed)
    assert stats["papers_loaded"] == 2
    assert stats["papers_quarantined"] == 1

    conflicts = detect_conflicts(store, group_by="formula", rel_spread_threshold=0.02)
    assert len(conflicts) == 1
    assert conflicts[0]["has_method_gap"] is True
    # Weighted consensus must lean closer to high-quality Experimental (950) than low-quality DFT (1040)
    assert 950.0 < conflicts[0]["weighted_consensus"] < 995.0

    rag = hybrid_query(store, "Curie temperature FeCoNiPd")
    assert rag["records"][0]["doc_id"] == "high_exp"
    assert all(r["doc_id"] != "bad_retracted" for r in rag["records"])

    exp_info = export_ml_dataset(store, tmp_path / "exports", min_quality_score=20.0)
    store.close()
    assert exp_info["rows_exported"] == 2
    assert Path(exp_info["csv_path"]).is_file()
    assert Path(exp_info["provenance_path"]).is_file()
    assert Path(exp_info["bibtex_path"]).is_file()
