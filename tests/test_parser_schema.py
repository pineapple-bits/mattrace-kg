from pathlib import Path
from mattrace.ingest.parser import extract_identifiers
from mattrace.models.provenance import ParsedPaper


def test_extract_identifiers():
    s = "Published in Acta Materialia. DOI: 10.1016/j.actamat.2024.119876. arXiv:2402.09123v1."
    assert extract_identifiers(s, "p.pdf") == ("10.1016/j.actamat.2024.119876", "2402.09123v1")


def test_filename_fallback():
    assert extract_identifiers("none", "arxiv_2308.04512v2.pdf") == (None, "2308.04512v2")


def test_artifacts():
    for pfile in Path("data/parsed").glob("*/parsed_paper.json"):
        p = ParsedPaper.model_validate_json(pfile.read_text(encoding="utf-8"))
        assert p.num_pages >= 1 and len(p.chunks) > 0 and Path(p.markdown_path).is_file()
        assert all(Path(t.csv_path).is_file() for t in p.tables)
