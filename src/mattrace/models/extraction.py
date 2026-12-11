from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field
from mattrace.models.provenance import BoundingBoxModel

MethodType = Literal["Experimental", "DFT", "CALPHAD", "ML", "Unknown"]


class RawExtractionCandidate(BaseModel):
    material_raw: str
    crystal_phase: Optional[str] = None
    processing: Optional[str] = None
    property_name: str
    value: float
    uncertainty: Optional[str] = None
    unit_raw: str = ""
    method: MethodType = "Unknown"
    verbatim_quote: str


class VerifiedMeasurement(BaseModel):
    record_id: str
    doc_id: str
    chunk_id: str
    page_no: int = Field(..., ge=1)
    section_heading: str
    table_id: Optional[str] = None
    bbox: Optional[BoundingBoxModel] = None
    material_raw: str
    canonical_formula: str
    system_key: str
    elements: list[str]
    crystal_phase: Optional[str] = None
    processing: Optional[str] = None
    property_name: str
    value_raw: float
    unit_raw: str
    value_si: float
    unit_si: str
    uncertainty: Optional[str] = None
    method: MethodType = "Unknown"
    epistemic_weight: float = Field(..., ge=0.0, le=1.0)
    verbatim_quote: str
    grounding_score: float = Field(..., ge=0.0, le=1.0)
    is_grounded: bool
    extraction_backend: str


class PaperExtractions(BaseModel):
    doc_id: str
    source_quality_score: Optional[float] = None
    source_tier: Optional[str] = None
    quarantined: bool = False
    extraction_backend: str
    total_candidates: int = 0
    grounded_count: int = 0
    rejected_ungrounded: int = 0
    measurements: list[VerifiedMeasurement] = Field(default_factory=list)
