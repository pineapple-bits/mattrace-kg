from __future__ import annotations
import logging
import re
from pathlib import Path
from typing import Any, Optional

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from mattrace.models.provenance import BoundingBoxModel, EvidenceChunk, ParsedPaper, TableArtifact

logger = logging.getLogger(__name__)
DOI_REGEX = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
ARXIV_TEXT_RE = re.compile(r"(?:arXiv:\s*|arxiv\.org/(?:abs|pdf)/)(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
ARXIV_FILE_RE = re.compile(r"(?:^|[^0-9])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?)(?:[^0-9]|$)", re.IGNORECASE)
TEXT_LABELS = {"TEXT": "text", "PARAGRAPH": "text", "LIST_ITEM": "list_item", "CAPTION": "caption", "FORMULA": "formula"}


def extract_identifiers(full_text: str, filename: str) -> tuple[Optional[str], Optional[str]]:
    head = full_text[:6000]
    doi_m = DOI_REGEX.search(head)
    doi = doi_m.group(1).rstrip(".,;)]}") if doi_m else None
    m = ARXIV_TEXT_RE.search(head) or ARXIV_FILE_RE.search(filename)
    return doi, (m.group(1) if m else None)


def _extract_provenance(item: Any, doc: Any) -> tuple[int, Optional[BoundingBoxModel]]:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return 1, None
    p0 = prov[0]
    page_no = int(getattr(p0, "page_no", 1) or 1)
    raw = getattr(p0, "bbox", None)
    if raw is None:
        return page_no, None
    bbox = raw
    origin = getattr(getattr(raw, "coord_origin", None), "name", str(getattr(raw, "coord_origin", "TOPLEFT")))
    if origin.upper() == "BOTTOMLEFT":
        try:
            pages = getattr(doc, "pages", {}) or {}
            if page_no in pages and hasattr(raw, "to_top_left_origin"):
                bbox = raw.to_top_left_origin(pages[page_no].size.height)
                origin = "TOPLEFT"
        except Exception:
            pass
    return page_no, BoundingBoxModel(
        l=round(float(bbox.l), 2), t=round(float(bbox.t), 2),
        r=round(float(bbox.r), 2), b=round(float(bbox.b), 2),
        coord_origin=origin.upper(),
    )


def _safe_caption(item: Any, doc: Any) -> Optional[str]:
    cap = getattr(item, "caption_text", None)
    if callable(cap):
        try:
            return cap(doc).strip() or None
        except Exception:
            return None
    return cap.strip() or None if isinstance(cap, str) else None


class ProvenancePDFParser:
    def __init__(self, enable_ocr: bool = False) -> None:
        opts = PdfPipelineOptions()
        opts.do_ocr = enable_ocr
        opts.do_table_structure = True
        self.converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    def parse_pdf(self, pdf_path: Path, output_root: Path, max_pages: Optional[int] = None) -> ParsedPaper:
        pdf_path = pdf_path.resolve()
        doc_id = re.sub(r"[^A-Za-z0-9._-]+", "_", pdf_path.stem)
        doc_dir = output_root / doc_id
        tbl_dir = doc_dir / "tables"
        tbl_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Converting %s ...", pdf_path.name)
        kwargs: dict[str, Any] = {"max_num_pages": max_pages} if max_pages is not None else {}
        doc = self.converter.convert(pdf_path, **kwargs).document

        full_md = doc.export_to_markdown()
        md_path = doc_dir / "full_document.md"
        md_path.write_text(full_md, encoding="utf-8")

        doi, arxiv_id = extract_identifiers(full_md, pdf_path.name)
        num_pages = max(len(getattr(doc, "pages", {}) or {}), 1)
        chunks: list[EvidenceChunk] = []
        tables: list[TableArtifact] = []
        section, c_idx, t_idx = "Title / Abstract", 0, 0

        for item, _ in doc.iterate_items():
            lbl = getattr(getattr(item, "label", None), "name", str(getattr(item, "label", "") or "")).upper()
            if lbl == "SECTION_HEADER":
                h = (getattr(item, "text", "") or "").strip()
                if h:
                    section = h
                continue
            if lbl == "TABLE":
                t_idx += 1
                tid = f"{doc_id}_table_{t_idx:03d}"
                page_no, bbox = _extract_provenance(item, doc)
                cap = _safe_caption(item, doc)
                try:
                    df = item.export_to_dataframe(doc=doc)
                except Exception as exc:
                    logger.warning("Table export failed (%s): %s", tid, exc)
                    continue
                csv_path = tbl_dir / f"table_{t_idx:03d}.csv"
                df.to_csv(csv_path, index=False)
                try:
                    t_md = df.to_markdown(index=False)
                except Exception:
                    t_md = df.to_csv(index=False)
                tables.append(TableArtifact(
                    table_id=tid, page_no=page_no, section_heading=section, caption=cap,
                    bbox=bbox, csv_path=str(csv_path), markdown=t_md,
                    num_rows=int(df.shape[0]), num_cols=int(df.shape[1]),
                ))
                c_idx += 1
                t_text = f"Table Caption: {cap}\n{t_md}" if cap else t_md
                chunks.append(EvidenceChunk(
                    chunk_id=f"{doc_id}_chunk_{c_idx:04d}", doc_id=doc_id, element_type="table",
                    section_heading=section, page_no=page_no, bbox=bbox,
                    text=t_text, char_count=len(t_text), table_id=tid,
                ))
                continue
            if lbl in TEXT_LABELS:
                text = (getattr(item, "text", "") or "").strip()
                if len(text) < 15:
                    continue
                c_idx += 1
                page_no, bbox = _extract_provenance(item, doc)
                chunks.append(EvidenceChunk(
                    chunk_id=f"{doc_id}_chunk_{c_idx:04d}", doc_id=doc_id, element_type=TEXT_LABELS[lbl],
                    section_heading=section, page_no=page_no, bbox=bbox, text=text, char_count=len(text),
                ))

        parsed = ParsedPaper(
            doc_id=doc_id, source_pdf=str(pdf_path), doi=doi, arxiv_id=arxiv_id,
            num_pages=num_pages, markdown_path=str(md_path), chunks=chunks, tables=tables,
        )
        (doc_dir / "parsed_paper.json").write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        return parsed
