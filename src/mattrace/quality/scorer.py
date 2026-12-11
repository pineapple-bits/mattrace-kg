from __future__ import annotations
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from mattrace.models.provenance import ParsedPaper
from mattrace.models.quality import QualityBreakdown, SourceQualityReport

OPENALEX_BASE = "https://api.openalex.org"
USER_AGENT = "MatTrace-KG/0.1 (scientific-provenance-pipeline)"


def _http_json(url: str, api_key: Optional[str] = None, timeout: int = 25) -> Optional[dict[str, Any]]:
    if api_key:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}api_key={urllib.parse.quote(api_key)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _arxiv_journal_doi(arxiv_id: str) -> Optional[str]:
    clean = re.sub(r"v\d+$", "", arxiv_id.strip(), flags=re.IGNORECASE)
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(clean)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        xml_bytes = urllib.request.urlopen(req, timeout=20).read()
        root = ET.fromstring(xml_bytes)
        ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
        entry = root.find("a:entry", ns)
        if entry is not None:
            doi = entry.findtext("x:doi", default="", namespaces=ns).strip()
            return doi or None
    except Exception:
        return None
    return None


def compute_quality_report(
    doc_id: str,
    work: Optional[dict[str, Any]],
    source: Optional[dict[str, Any]] = None,
    lookup_method: str = "offline",
    current_year: Optional[int] = None,
) -> SourceQualityReport:
    warnings: list[str] = []
    if not work:
        return SourceQualityReport(
            doc_id=doc_id,
            quality_score=10.0,
            tier="C_PREPRINT_OR_LOW",
            breakdown=QualityBreakdown(
                publication_status_pts=10.0, venue_impact_pts=0.0,
                citation_velocity_pts=0.0, metadata_openness_pts=0.0,
            ),
            lookup_method=lookup_method,
            warnings=["Work not found in OpenAlex; assigned baseline unverified score."],
        )

    year = work.get("publication_year")
    now_yr = current_year or datetime.now(timezone.utc).year
    age_yrs = max(1, (now_yr - int(year) + 1)) if year else 1
    cited = int(work.get("cited_by_count") or 0)
    cites_per_yr = round(cited / age_yrs, 2)

    is_retracted = bool(work.get("is_retracted", False))
    oa = work.get("open_access") or {}
    is_oa = bool(oa.get("is_oa", False))
    work_type = work.get("type")

    primary_loc = work.get("primary_location") or {}
    src_stub = primary_loc.get("source") or {}
    venue_name = (source or {}).get("display_name") or src_stub.get("display_name")
    venue_type = (source or {}).get("type") or src_stub.get("type")

    is_peer_reviewed = (venue_type == "journal" and work_type in {"article", "review", "letter"})
    if venue_type == "journal":
        pub_pts = 30.0 if is_peer_reviewed else 24.0
    elif venue_type == "conference":
        pub_pts = 22.0
    else:
        pub_pts = 10.0

    stats = (source or {}).get("summary_stats") or {}
    mean_2yr = stats.get("2yr_mean_citedness")
    h_idx = stats.get("h_index")

    if mean_2yr is not None and mean_2yr > 0:
        venue_pts = min(25.0, 25.0 * math.log1p(float(mean_2yr)) / math.log1p(15.0))
    elif h_idx is not None and h_idx > 0:
        venue_pts = min(25.0, 25.0 * math.log1p(float(h_idx)) / math.log1p(200.0))
    else:
        venue_pts = 0.0
        if venue_type == "journal":
            warnings.append("Venue impact metrics unavailable from OpenAlex source record.")

    vel_pts = min(25.0, 25.0 * math.log1p(cites_per_yr) / math.log1p(25.0))

    raw_doi = work.get("doi") or ""
    resolved_doi = raw_doi.replace("https://doi.org/", "").strip() or None
    meta_pts = (8.0 if resolved_doi else 0.0) + (6.0 if venue_name else 0.0) + (6.0 if is_oa else 0.0)

    breakdown = QualityBreakdown(
        publication_status_pts=round(pub_pts, 2),
        venue_impact_pts=round(venue_pts, 2),
        citation_velocity_pts=round(vel_pts, 2),
        metadata_openness_pts=round(meta_pts, 2),
    )

    if is_retracted:
        total = 0.0
        tier = "QUARANTINED_RETRACTED"
        warnings.append("RETRACTED PAPER: Quarantined from downstream RAG and dataset export.")
    else:
        total = round(min(100.0, pub_pts + venue_pts + vel_pts + meta_pts), 2)
        tier = "A_HIGH" if total >= 72.0 else ("B_MODERATE" if total >= 45.0 else "C_PREPRINT_OR_LOW")

    return SourceQualityReport(
        doc_id=doc_id,
        openalex_id=work.get("id"),
        resolved_doi=resolved_doi,
        title=work.get("display_name"),
        publication_year=year,
        work_type=work_type,
        venue_name=venue_name,
        venue_type=venue_type,
        is_peer_reviewed=is_peer_reviewed,
        is_retracted=is_retracted,
        is_oa=is_oa,
        cited_by_count=cited,
        citations_per_year=cites_per_yr,
        venue_2yr_mean_citedness=round(float(mean_2yr), 2) if mean_2yr is not None else None,
        venue_h_index=int(h_idx) if h_idx is not None else None,
        quality_score=total,
        tier=tier,
        breakdown=breakdown,
        lookup_method=lookup_method,
        warnings=warnings,
    )


class OpenAlexQualityScorer:
    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY")

    def score_paper(self, paper: ParsedPaper) -> SourceQualityReport:
        work: Optional[dict[str, Any]] = None
        method = "unresolved"

        if paper.doi:
            work = _http_json(f"{OPENALEX_BASE}/works/doi:{urllib.parse.quote(paper.doi, safe='/:')}", self.api_key)
            if work:
                method = "openalex:doi"

        if not work and paper.arxiv_id:
            clean = re.sub(r"v\d+$", "", paper.arxiv_id.strip(), flags=re.IGNORECASE)
            j_doi = _arxiv_journal_doi(clean)
            if j_doi:
                work = _http_json(f"{OPENALEX_BASE}/works/doi:{urllib.parse.quote(j_doi, safe='/:')}", self.api_key)
                if work:
                    method = "arxiv->openalex:journal_doi"
            if not work:
                work = _http_json(f"{OPENALEX_BASE}/works/arxiv:{urllib.parse.quote(clean)}", self.api_key)
                if work:
                    method = "openalex:arxiv"

        source: Optional[dict[str, Any]] = None
        if work:
            src_id = ((work.get("primary_location") or {}).get("source") or {}).get("id")
            if src_id:
                short_id = src_id.rstrip("/").split("/")[-1]
                try:
                    source = _http_json(f"{OPENALEX_BASE}/sources/{short_id}", self.api_key)
                except Exception:
                    source = None

        return compute_quality_report(paper.doc_id, work, source, lookup_method=method)

    def score_and_save(self, parsed_json_path: Path) -> SourceQualityReport:
        paper = ParsedPaper.model_validate_json(parsed_json_path.read_text(encoding="utf-8"))
        report = self.score_paper(paper)
        out_path = parsed_json_path.parent / "quality_report.json"
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
