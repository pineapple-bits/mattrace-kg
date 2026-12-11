from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class QualityBreakdown(BaseModel):
    publication_status_pts: float = Field(..., ge=0, le=30)
    venue_impact_pts: float = Field(..., ge=0, le=25)
    citation_velocity_pts: float = Field(..., ge=0, le=25)
    metadata_openness_pts: float = Field(..., ge=0, le=20)


class SourceQualityReport(BaseModel):
    doc_id: str
    openalex_id: Optional[str] = None
    resolved_doi: Optional[str] = None
    title: Optional[str] = None
    publication_year: Optional[int] = None
    work_type: Optional[str] = None
    venue_name: Optional[str] = None
    venue_type: Optional[str] = None
    is_peer_reviewed: bool = False
    is_retracted: bool = False
    is_oa: bool = False
    cited_by_count: int = 0
    citations_per_year: float = 0.0
    venue_2yr_mean_citedness: Optional[float] = None
    venue_h_index: Optional[int] = None
    quality_score: float = Field(..., ge=0, le=100)
    tier: Literal["A_HIGH", "B_MODERATE", "C_PREPRINT_OR_LOW", "QUARANTINED_RETRACTED"]
    breakdown: QualityBreakdown
    lookup_method: str
    warnings: list[str] = Field(default_factory=list)
