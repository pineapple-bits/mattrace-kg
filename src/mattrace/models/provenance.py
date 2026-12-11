from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


class BoundingBoxModel(BaseModel):
    l: float
    t: float
    r: float
    b: float
    coord_origin: str = "TOPLEFT"


class EvidenceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    element_type: Literal["text", "list_item", "table", "caption", "formula"]
    section_heading: str
    page_no: int = Field(..., ge=1)
    bbox: Optional[BoundingBoxModel] = None
    text: str
    char_count: int = Field(..., ge=0)
    table_id: Optional[str] = None


class TableArtifact(BaseModel):
    table_id: str
    page_no: int = Field(..., ge=1)
    section_heading: str
    caption: Optional[str] = None
    bbox: Optional[BoundingBoxModel] = None
    csv_path: str
    markdown: str
    num_rows: int = Field(..., ge=0)
    num_cols: int = Field(..., ge=0)


class ParsedPaper(BaseModel):
    doc_id: str
    source_pdf: str
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    num_pages: int = Field(..., ge=1)
    markdown_path: str
    chunks: list[EvidenceChunk] = Field(default_factory=list)
    tables: list[TableArtifact] = Field(default_factory=list)
