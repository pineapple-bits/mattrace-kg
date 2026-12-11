from __future__ import annotations
import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Optional

from mattrace.extract.normalizer import (
    EPISTEMIC_WEIGHTS,
    canonicalize_formula,
    normalize_property_and_unit,
    verify_grounding,
)
from mattrace.models.extraction import (
    PaperExtractions,
    RawExtractionCandidate,
    VerifiedMeasurement,
)
from mattrace.models.provenance import EvidenceChunk, ParsedPaper
from mattrace.models.quality import SourceQualityReport

logger = logging.getLogger(__name__)

NUM_VAL_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:\(([^)]+)\))?\s*$")
HEADER_UNIT_RE = re.compile(r"^(.*?)\s*\(([^)]+)\)\s*$")
PROC_HINTS = ("as-cast", "annealed", "arc-melted", "sintered", "quenched", "homogenized", "cold-rolled")

LLM_SYSTEM_PROMPT = """You are a strict Materials Science data extraction engine.
Extract ALL quantitative material property measurements from the provided text or table chunk.
Return ONLY valid JSON: {"records": [ ... ]} where each record has:
- material_raw (string: chemical formula or alloy composition)
- crystal_phase (string or null: e.g., FCC, BCC, HCP, B2)
- processing (string or null: e.g., as-cast, annealed at 800 C)
- property_name (string: e.g., Curie temperature, saturation magnetization, lattice parameter)
- value (number: numeric value only)
- uncertainty (string or null: e.g., "2" or "0.05")
- unit_raw (string: e.g., "K", "°C", "Å", "µB/f.u.")
- method ("Experimental" | "DFT" | "CALPHAD" | "ML" | "Unknown")
- verbatim_quote (string: exact substring copied verbatim from the chunk containing the number)
If no quantitative measurements exist, return {"records": []}."""


def _infer_method_from_text(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("dft", "vasp", "quantum espresso", "first-principles", "ab initio", "kkr")):
        return "DFT"
    if any(k in low for k in ("calphad", "thermo-calc", "pandat")):
        return "CALPHAD"
    if any(k in low for k in ("edx", "xrd", "squid", "vsm", "as-cast", "annealed", "measured", "experimental")):
        return "Experimental"
    return "Unknown"


def extract_from_table_chunk(chunk: EvidenceChunk) -> list[RawExtractionCandidate]:
    """Deterministic parser for Docling Markdown tables (fast offline baseline)."""
    lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
    table_lines = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
    if len(table_lines) < 3:
        return []

    headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
    data_rows = table_lines[2:]
    method = _infer_method_from_text(chunk.text)

    comp_idx = next((i for i, h in enumerate(headers) if any(k in h.lower() for k in ("composition", "formula"))), None)
    sample_idx = next((i for i, h in enumerate(headers) if any(k in h.lower() for k in ("sample", "alloy", "material", "system"))), None)
    mat_idx = comp_idx if comp_idx is not None else (sample_idx if sample_idx is not None else 0)

    candidates: list[RawExtractionCandidate] = []
    for row_line in data_rows:
        cells = [c.strip() for c in row_line.strip("|").split("|")]
        if len(cells) != len(headers):
            continue

        mat_raw = cells[mat_idx]
        if not mat_raw or mat_raw == "-":
            continue

        processing: Optional[str] = None
        sample_cell = cells[sample_idx] if sample_idx is not None else mat_raw
        low_sample = sample_cell.lower()
        for hint in PROC_HINTS:
            if hint in low_sample:
                processing = hint
                break

        for col_i, cell in enumerate(cells):
            if col_i in {comp_idx, sample_idx}:
                continue
            m = NUM_VAL_RE.match(cell)
            if not m:
                continue
            val = float(m.group(1))
            unc = m.group(2)
            hdr = headers[col_i]
            hm = HEADER_UNIT_RE.match(hdr)
            prop_name, unit_raw = (hm.group(1).strip(), hm.group(2).strip()) if hm else (hdr, "")

            candidates.append(
                RawExtractionCandidate(
                    material_raw=mat_raw,
                    processing=processing,
                    property_name=prop_name,
                    value=val,
                    uncertainty=unc,
                    unit_raw=unit_raw,
                    method=method,  # type: ignore
                    verbatim_quote=row_line,
                )
            )
    return candidates


def _parse_llm_json(raw_text: str) -> list[RawExtractionCandidate]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S)
    data = json.loads(cleaned)
    items = data.get("records", data) if isinstance(data, dict) else data
    out: list[RawExtractionCandidate] = []
    for item in items if isinstance(items, list) else []:
        try:
            out.append(RawExtractionCandidate.model_validate(item))
        except Exception:
            continue
    return out


def extract_with_ollama(chunk: EvidenceChunk, model: str, base_url: str) -> list[RawExtractionCandidate]:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": f"Section: {chunk.section_heading}\n\n{chunk.text}"},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (body.get("message") or {}).get("content", "{}")
    return _parse_llm_json(content)


def extract_with_openai_compat(chunk: EvidenceChunk, model: str, base_url: str, api_key: str) -> list[RawExtractionCandidate]:
    import time
    import urllib.error

    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": f"Section: {chunk.section_heading}\n\n{chunk.text}"},
        ],
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "MatTrace-KG/0.1",
    }

    max_retries = 5
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data_bytes, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            time.sleep(1.5)
            content = body["choices"][0]["message"]["content"]
            return _parse_llm_json(content)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 502, 503, 504) and attempt < max_retries:
                retry_after = e.headers.get("Retry-After")
                m = re.search(r"try again in\s+([0-9.]+)\s*s", err_body, re.IGNORECASE)
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    wait = float(retry_after) + 0.5
                elif m:
                    wait = float(m.group(1)) + 0.5
                else:
                    wait = min(30.0, (2 ** attempt) * 3.0)
                logger.warning("HTTP %d from %s — sleeping %.1fs (retry %d/%d)...", e.code, url, wait, attempt + 1, max_retries)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}") from e
    return []


def _is_candidate_chunk(chunk: EvidenceChunk) -> bool:
    if chunk.element_type == "table":
        return True
    low = chunk.text.lower()
    has_digit = any(ch.isdigit() for ch in low)
    keywords = ("curie", "tc", "kelvin", "magnet", "alloy", "lattice", "gpa", "mpa", "hardness", "dft", "calphad")
    return has_digit and any(k in low for k in keywords)


class ProvenanceExtractor:
    def __init__(
        self,
        backend: str = "table",
        model: str = "qwen2.5:7b",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self.base_url = base_url or (
            os.getenv("OLLAMA_HOST", "http://localhost:11434")
            if backend == "ollama"
            else os.getenv("OPENAI_BASE_URL", "[https://api.openai.com/v1](https://api.openai.com/v1)")
        )
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")

    def extract_paper(
        self,
        parsed_json_path: Path,
        allow_retracted: bool = False,
        max_chunks: Optional[int] = None,
    ) -> PaperExtractions:
        paper = ParsedPaper.model_validate_json(parsed_json_path.read_text(encoding="utf-8"))
        q_path = parsed_json_path.parent / "quality_report.json"
        q_report: Optional[SourceQualityReport] = (
            SourceQualityReport.model_validate_json(q_path.read_text(encoding="utf-8"))
            if q_path.is_file()
            else None
        )

        if q_report and q_report.is_retracted and not allow_retracted:
            res = PaperExtractions(
                doc_id=paper.doc_id,
                source_quality_score=q_report.quality_score,
                source_tier=q_report.tier,
                quarantined=True,
                extraction_backend=self.backend,
            )
            (parsed_json_path.parent / "extractions.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
            return res

        chunks = (
            [c for c in paper.chunks if c.element_type == "table"]
            if self.backend == "table"
            else [c for c in paper.chunks if _is_candidate_chunk(c)]
        )
        if max_chunks is not None:
            chunks = chunks[:max_chunks]

        verified: list[VerifiedMeasurement] = []
        total_cand = 0
        rejected = 0
        rec_idx = 0

        for ch in chunks:
            if self.backend == "table":
                cands = extract_from_table_chunk(ch)
            elif self.backend == "ollama":
                cands = extract_with_ollama(ch, self.model, self.base_url)
            elif self.backend == "openai":
                if not self.api_key:
                    raise RuntimeError("Set OPENAI_API_KEY or pass --api-key for --backend openai.")
                cands = extract_with_openai_compat(ch, self.model, self.base_url, self.api_key)
            else:
                raise ValueError(f"Unknown backend: {self.backend}")

            total_cand += len(cands)
            for cand in cands:
                ok, g_score = verify_grounding(cand.verbatim_quote, cand.value, ch.text)
                if not ok:
                    rejected += 1
                    logger.warning("Rejected ungrounded candidate in %s: %s", ch.chunk_id, cand.model_dump())
                    continue

                canon, sys_key, elems = canonicalize_formula(cand.material_raw)
                if sys_key == "UNKNOWN":
                    continue

                prop_norm, val_si, unit_si = normalize_property_and_unit(cand.property_name, cand.value, cand.unit_raw)
                rec_idx += 1
                verified.append(
                    VerifiedMeasurement(
                        record_id=f"{paper.doc_id}_rec_{rec_idx:04d}",
                        doc_id=paper.doc_id,
                        chunk_id=ch.chunk_id,
                        page_no=ch.page_no,
                        section_heading=ch.section_heading,
                        table_id=ch.table_id,
                        bbox=ch.bbox,
                        material_raw=cand.material_raw,
                        canonical_formula=canon,
                        system_key=sys_key,
                        elements=elems,
                        crystal_phase=cand.crystal_phase,
                        processing=cand.processing,
                        property_name=prop_norm,
                        value_raw=cand.value,
                        unit_raw=cand.unit_raw,
                        value_si=val_si,
                        unit_si=unit_si,
                        uncertainty=cand.uncertainty,
                        method=cand.method,
                        epistemic_weight=EPISTEMIC_WEIGHTS.get(cand.method, 0.70),
                        verbatim_quote=cand.verbatim_quote,
                        grounding_score=g_score,
                        is_grounded=True,
                        extraction_backend=self.backend,
                    )
                )

        res = PaperExtractions(
            doc_id=paper.doc_id,
            source_quality_score=q_report.quality_score if q_report else None,
            source_tier=q_report.tier if q_report else None,
            quarantined=False,
            extraction_backend=self.backend,
            total_candidates=total_cand,
            grounded_count=len(verified),
            rejected_ungrounded=rejected,
            measurements=verified,
        )
        (parsed_json_path.parent / "extractions.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res
