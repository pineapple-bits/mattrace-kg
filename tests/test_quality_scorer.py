from pathlib import Path
from mattrace.models.quality import SourceQualityReport
from mattrace.quality.scorer import compute_quality_report


def test_retracted_paper_is_quarantined():
    work = {
        "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1038/example",
        "display_name": "Retracted Superconductor", "publication_year": 2023,
        "type": "article", "is_retracted": True, "cited_by_count": 400,
        "open_access": {"is_oa": True}, "primary_location": {"source": {"display_name": "Nature", "type": "journal"}},
    }
    r = compute_quality_report("retracted_doc", work, {"summary_stats": {"2yr_mean_citedness": 40.0, "h_index": 1200}}, current_year=2026)
    assert r.quality_score == 0.0
    assert r.tier == "QUARANTINED_RETRACTED"
    assert r.is_retracted is True


def test_high_impact_journal_scores_high():
    work = {
        "id": "https://openalex.org/W2", "doi": "https://doi.org/10.1016/j.actamat.2024.1",
        "display_name": "High-Tc HEA", "publication_year": 2024,
        "type": "article", "is_retracted": False, "cited_by_count": 45,
        "open_access": {"is_oa": True}, "primary_location": {"source": {"display_name": "Acta Materialia", "type": "journal"}},
    }
    r = compute_quality_report("acta_doc", work, {"summary_stats": {"2yr_mean_citedness": 8.5, "h_index": 380}}, current_year=2026)
    assert r.quality_score >= 75.0
    assert r.tier == "A_HIGH"
    assert r.is_peer_reviewed is True


def test_uncited_preprint_scores_lower():
    work = {
        "id": "https://openalex.org/W3", "doi": "https://doi.org/10.48550/arxiv.2601.00001",
        "display_name": "Draft Preprint", "publication_year": 2026,
        "type": "preprint", "is_retracted": False, "cited_by_count": 0,
        "open_access": {"is_oa": True}, "primary_location": {"source": {"display_name": "arXiv", "type": "repository"}},
    }
    r = compute_quality_report("preprint_doc", work, None, current_year=2026)
    assert r.quality_score < 45.0
    assert r.tier == "C_PREPRINT_OR_LOW"


def test_saved_quality_reports_valid():
    for rf in Path("data/parsed").glob("*/quality_report.json"):
        r = SourceQualityReport.model_validate_json(rf.read_text(encoding="utf-8"))
        assert 0.0 <= r.quality_score <= 100.0
