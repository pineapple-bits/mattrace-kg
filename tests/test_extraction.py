from pathlib import Path
from mattrace.extract.extractor import extract_from_table_chunk
from mattrace.extract.normalizer import (
    canonicalize_formula,
    normalize_property_and_unit,
    verify_grounding,
)
from mattrace.models.extraction import PaperExtractions
from mattrace.models.provenance import EvidenceChunk


def test_canonicalize_edx_formula_with_uncertainties():
    canon, sys_key, elems = canonicalize_formula("Fe24.8(8)Co26(1)Ni25.2(5)Pd24(1)")
    assert sys_key == "Co-Fe-Ni-Pd"
    assert elems == ["Co", "Fe", "Ni", "Pd"]
    assert canon.startswith("Co0.26Fe0.248")


def test_unit_normalization_celsius_to_kelvin():
    prop, val, unit = normalize_property_and_unit("Curie temperature TC", 700.0, "°C")
    assert prop == "curie_temperature"
    assert val == 973.15
    assert unit == "K"


def test_grounding_gate_blocks_hallucinated_number():
    chunk = "FeCoNiPd exhibits a Curie temperature of 947 K in the as-cast state."
    ok_real, score_real = verify_grounding("Curie temperature of 947 K", 947.0, chunk)
    ok_fake, score_fake = verify_grounding("Curie temperature of 1250 K", 1250.0, chunk)
    assert ok_real is True and score_real == 1.0
    assert ok_fake is False and score_fake == 0.0


def test_table_extractor_parses_hea_table():
    md = (
        "Table Caption: Magnetic properties measured by EDX and SQUID.\n"
        "| sample | atomic composition | TC (K) | Ms (µB/f.u.) |\n"
        "|:---|:---|---:|---:|\n"
        "| FeCoNiPd (as-cast) | Fe24.8(8)Co26(1)Ni25.2(5)Pd24(1) | 947 | 1.478 |"
    )
    chunk = EvidenceChunk(
        chunk_id="c1", doc_id="d1", element_type="table",
        section_heading="Results", page_no=2, text=md, char_count=len(md), table_id="t1",
    )
    cands = extract_from_table_chunk(chunk)
    assert len(cands) == 2
    assert cands[0].processing == "as-cast"
    assert cands[0].value == 947.0


def test_saved_extractions_valid():
    for ef in Path("data/parsed").glob("*/extractions.json"):
        ext = PaperExtractions.model_validate_json(ef.read_text(encoding="utf-8"))
        assert ext.grounded_count == len(ext.measurements)
        assert all(m.is_grounded for m in ext.measurements)
