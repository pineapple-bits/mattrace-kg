from __future__ import annotations
import json
import tempfile
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mattrace.kg.conflicts import detect_conflicts
from mattrace.kg.exporter import export_ml_dataset
from mattrace.kg.store import KnowledgeGraphStore
from mattrace.rag.retriever import hybrid_query

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MatTrace-KG · Provenance & Dataset Explorer</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --green: #15803d;
    --green-bg: #f0fdf4;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --red: #b91c1c;
    --red-bg: #fef2f2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); line-height: 1.45; }
  header {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 14px 24px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
  }
  header h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
  header span { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .export-bar { display: flex; gap: 8px; flex-wrap: wrap; }
  button, .btn {
    border: 1px solid var(--border); background: var(--surface); color: var(--text);
    padding: 6px 12px; border-radius: 6px; font-size: 13px; font-weight: 500; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  }
  button:hover:not(:disabled), .btn:hover { background: #f1f5f9; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .btn-primary:hover:not(:disabled) { background: #1d4ed8; }
  .container { max-width: 1520px; margin: 0 auto; padding: 18px 22px; }
  .kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;
  }
  .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 22px; font-weight: 700; margin-top: 2px; font-family: var(--mono); }
  .controls {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 14px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px;
  }
  .controls input[type="text"], .controls select {
    border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; background: #fff;
  }
  #searchInput { flex: 1 1 280px; min-width: 220px; }
  #propFilter { max-width: 210px; }
  #methodFilter { max-width: 145px; }
  .tabs { display: flex; gap: 6px; margin-bottom: 12px; flex-wrap: wrap; }
  .tab { padding: 7px 14px; border-radius: 6px; font-size: 13px; font-weight: 600; border: 1px solid transparent; }
  .tab.active { background: var(--accent-soft); color: var(--accent); border-color: #bfdbfe; }
  .workspace { display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 16px; align-items: start; }
  .panel {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; min-width: 0;
  }
  .table-wrap { width: 100%; overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th {
    text-align: left; padding: 9px 10px; background: #f8fafc; border-bottom: 1px solid var(--border);
    font-size: 11.5px; color: var(--muted); font-weight: 600; white-space: nowrap;
  }
  td { padding: 8px 10px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; }
  td.col-formula { max-width: 185px; word-break: break-all; }
  td.col-proc { max-width: 115px; word-break: break-word; }
  td.col-prop { max-width: 175px; word-break: break-word; }
  td.nowrap { white-space: nowrap; }
  tr.data-row { cursor: pointer; }
  tr.data-row:hover { background: #f8fafc; }
  tr.data-row.selected { background: var(--accent-soft); }
  .mono { font-family: var(--mono); font-size: 12px; }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
    font-family: var(--mono); white-space: nowrap;
  }
  .b-high { background: var(--green-bg); color: var(--green); border: 1px solid #bbf7d0; }
  .b-mod { background: var(--amber-bg); color: var(--amber); border: 1px solid #fde68a; }
  .b-low { background: #f1f5f9; color: var(--muted); border: 1px solid var(--border); }
  .b-conflict { background: var(--red-bg); color: var(--red); border: 1px solid #fecaca; margin-left: 5px; }
  .pager {
    display: flex; justify-content: space-between; align-items: center; padding: 10px 14px;
    background: #f8fafc; border-top: 1px solid var(--border); font-size: 12.5px; color: var(--muted);
  }
  .inspector { padding: 16px; position: sticky; top: 16px; }
  .inspector h3 { margin: 0 0 10px 0; font-size: 15px; }
  .meta-grid { display: grid; grid-template-columns: 102px minmax(0, 1fr); gap: 6px 10px; font-size: 12px; margin-bottom: 14px; }
  .meta-grid > div { word-break: break-word; }
  .meta-grid .k { color: var(--muted); font-weight: 600; }
  .quote-box {
    background: #f8fafc; border-left: 3px solid var(--accent); padding: 10px 12px;
    font-family: var(--mono); font-size: 11.5px; white-space: pre-wrap; word-break: break-word;
    border-radius: 0 6px 6px 0; max-height: 260px; overflow-y: auto;
  }
  .conflict-card { padding: 14px 16px; border-bottom: 1px solid var(--border); }
  .conflict-card:last-child { border-bottom: none; }
  @media (max-width: 1100px) {
    .kpis { grid-template-columns: repeat(2, 1fr); }
    .workspace { grid-template-columns: 1fr; }
    .inspector { position: static; }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>MatTrace-KG · Provenance & Dataset Explorer</h1>
    <span id="dbLabel">Auditable Materials Literature Knowledge Graph</span>
  </div>
  <div class="export-bar">
    <button onclick="downloadExport('csv')">Export CSV</button>
    <button onclick="downloadExport('provenance')">Export Provenance JSON</button>
    <button onclick="downloadExport('bibtex')">Export BibTeX</button>
  </div>
</header>

<div class="container">
  <div class="kpis">
    <div class="kpi"><div class="label">Active Papers</div><div class="val" id="kpiPapers">-</div></div>
    <div class="kpi"><div class="label">Quarantined</div><div class="val" id="kpiQuarantined">-</div></div>
    <div class="kpi"><div class="label">Canonical Materials</div><div class="val" id="kpiMaterials">-</div></div>
    <div class="kpi"><div class="label">Grounded Records</div><div class="val" id="kpiMeasurements">-</div></div>
    <div class="kpi"><div class="label">Flagged Spreads</div><div class="val" id="kpiConflicts">-</div></div>
  </div>

  <div class="controls">
    <input type="text" id="searchInput" placeholder="Hybrid RAG / Graph search (e.g., Curie temperature FeCoNiPd annealed)..." onkeydown="if(event.key==='Enter') loadRecords()" />
    <select id="propFilter" onchange="loadRecords()"><option value="">All Properties</option></select>
    <select id="methodFilter" onchange="loadRecords()">
      <option value="">All Methods</option>
      <option value="Experimental">Experimental</option>
      <option value="DFT">DFT</option>
      <option value="CALPHAD">CALPHAD</option>
      <option value="ML">ML</option>
      <option value="Unknown">Unknown</option>
    </select>
    <label style="font-size:13px;color:var(--muted);display:flex;align-items:center;gap:6px;white-space:nowrap;">
      Min Quality: <strong id="scoreVal" class="mono">0</strong>
      <input type="range" id="scoreSlider" min="0" max="90" step="5" value="0" oninput="document.getElementById('scoreVal').textContent=this.value" onchange="loadRecords()" />
    </label>
    <button class="btn-primary" onclick="loadRecords()">Query</button>
    <button onclick="resetFilters()">Reset</button>
  </div>

  <div class="tabs">
    <button class="tab active" id="tabRecords" onclick="switchTab('records')">Quality-Ranked Dataset</button>
    <button class="tab" id="tabConflicts" onclick="switchTab('conflicts')">Cross-Paper Spreads & Conflicts</button>
    <button class="tab" id="tabPapers" onclick="switchTab('papers')">Indexed Sources</button>
  </div>

  <div class="workspace">
    <div class="panel" id="mainPanel"></div>
    <div class="panel inspector" id="inspectorPanel">
      <h3>Provenance Inspector</h3>
      <p style="font-size:13px;color:var(--muted);">Click any dataset row to inspect its verbatim source quote, PDF page, bounding box, and OpenAlex credibility score.</p>
    </div>
  </div>
</div>

<script>
let currentRecords = [];
let overviewData = null;
let activeTab = 'records';
let pageIndex = 0;
const PAGE_SIZE = 50;

function tierBadge(score, tier) {
  const cls = score >= 72 ? 'b-high' : (score >= 45 ? 'b-mod' : 'b-low');
  return `<span class="badge ${cls}">${Number(score).toFixed(1)} · ${tier.split('_')[0]}</span>`;
}

async function init() {
  const res = await fetch('/api/overview');
  overviewData = await res.json();
  const s = overviewData.summary;
  document.getElementById('kpiPapers').textContent = s.active_papers;
  document.getElementById('kpiQuarantined').textContent = s.quarantined_papers;
  document.getElementById('kpiMaterials').textContent = s.materials;
  document.getElementById('kpiMeasurements').textContent = s.measurements;
  document.getElementById('kpiConflicts').textContent = overviewData.conflicts.length;

  const propSel = document.getElementById('propFilter');
  overviewData.properties.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p;
    opt.textContent = p.length > 34 ? p.slice(0, 32) + '…' : p;
    opt.title = p;
    propSel.appendChild(opt);
  });
  await loadRecords();
}

async function loadRecords() {
  const params = new URLSearchParams({
    q: document.getElementById('searchInput').value.trim(),
    min_score: document.getElementById('scoreSlider').value,
    property: document.getElementById('propFilter').value,
    method: document.getElementById('methodFilter').value,
  });
  const res = await fetch('/api/records?' + params.toString());
  const data = await res.json();
  currentRecords = data.records || [];
  pageIndex = 0;
  if (activeTab === 'records') renderRecords();
}

function resetFilters() {
  document.getElementById('searchInput').value = '';
  document.getElementById('propFilter').value = '';
  document.getElementById('methodFilter').value = '';
  document.getElementById('scoreSlider').value = '0';
  document.getElementById('scoreVal').textContent = '0';
  loadRecords();
}

function switchTab(tab) {
  activeTab = tab;
  ['records', 'conflicts', 'papers'].forEach(t => {
    document.getElementById('tab' + t.charAt(0).toUpperCase() + t.slice(1)).classList.toggle('active', t === tab);
  });
  if (tab === 'records') renderRecords();
  else if (tab === 'conflicts') renderConflicts();
  else renderPapers();
}

function changePage(delta) {
  const maxPage = Math.max(0, Math.ceil(currentRecords.length / PAGE_SIZE) - 1);
  pageIndex = Math.min(maxPage, Math.max(0, pageIndex + delta));
  renderRecords();
}

function renderRecords() {
  const panel = document.getElementById('mainPanel');
  if (!currentRecords.length) {
    panel.innerHTML = '<div style="padding:24px;color:var(--muted);">No grounded records match the current filters.</div>';
    return;
  }
  const start = pageIndex * PAGE_SIZE;
  const end = Math.min(start + PAGE_SIZE, currentRecords.length);
  const slice = currentRecords.slice(start, end);

  const rows = slice.map((r, i) => {
    const idx = start + i;
    return `
      <tr class="data-row" id="row-${idx}" onclick="inspectRecord(${idx})">
        <td class="mono col-formula"><strong>${r.canonical_formula}</strong><div style="color:var(--muted);font-size:11px;">${r.system_key}</div></td>
        <td class="col-proc">${r.processing || '<span style="color:var(--muted)">—</span>'}</td>
        <td class="col-prop">${r.property_name}${r.has_conflict ? '<span class="badge b-conflict">SPREAD</span>' : ''}</td>
        <td class="mono nowrap"><strong>${r.value_si}</strong> ${r.unit_si}</td>
        <td class="nowrap">${r.method}</td>
        <td class="nowrap">${tierBadge(r.quality_score, r.tier)}</td>
        <td class="mono nowrap">p.${r.page_no}</td>
      </tr>
    `;
  }).join('');

  panel.innerHTML = `
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Canonical Formula</th><th>Processing</th><th>Property</th>
            <th>Value (SI)</th><th>Method</th><th>Source Quality</th><th>Loc</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div class="pager">
      <span>Showing <strong class="mono">${start + 1}–${end}</strong> of <strong class="mono">${currentRecords.length}</strong> records</span>
      <div style="display:flex;gap:6px;">
        <button onclick="changePage(-1)" ${pageIndex === 0 ? 'disabled' : ''}>← Prev</button>
        <button onclick="changePage(1)" ${end >= currentRecords.length ? 'disabled' : ''}>Next →</button>
      </div>
    </div>
  `;
  inspectRecord(start);
}

function inspectRecord(idx) {
  document.querySelectorAll('tr.data-row').forEach(el => el.classList.remove('selected'));
  const row = document.getElementById('row-' + idx);
  if (row) row.classList.add('selected');
  const r = currentRecords[idx];
  if (!r) return;
  const bbox = r.bbox_json ? JSON.parse(r.bbox_json) : null;
  const bboxStr = bbox ? `[${bbox.l}, ${bbox.t}, ${bbox.r}, ${bbox.b}]` : 'N/A';
  const doiHtml = r.doi ? `<a href="https://doi.org/${r.doi}" target="_blank">${r.doi}</a>` : (r.arxiv_id || 'N/A');
  document.getElementById('inspectorPanel').innerHTML = `
    <h3>Provenance Inspector</h3>
    <div class="meta-grid">
      <div class="k">Record ID</div><div class="mono">${r.record_id}</div>
      <div class="k">Raw Formula</div><div class="mono">${r.material_raw}</div>
      <div class="k">Canonical</div><div class="mono">${r.canonical_formula}</div>
      <div class="k">Value</div><div class="mono">${r.value_si} ${r.unit_si} (raw: ${r.value_raw} ${r.unit_raw})</div>
      <div class="k">Method</div><div>${r.method} (weight=${r.epistemic_weight})</div>
      <div class="k">Source</div><div>${r.venue_name || 'Preprint'} (${r.publication_year || 'n/a'})</div>
      <div class="k">DOI / ID</div><div class="mono">${doiHtml}</div>
      <div class="k">Quality</div><div>${tierBadge(r.quality_score, r.tier)}</div>
      <div class="k">Section</div><div>${r.section_heading}</div>
      <div class="k">Page / Table</div><div class="mono">Page ${r.page_no}${r.table_id ? ' · ' + r.table_id : ''}</div>
      <div class="k">PDF BBox</div><div class="mono">${bboxStr}</div>
      <div class="k">Grounding</div><div class="mono">${r.grounding_score} (${r.extraction_backend || 'verified'})</div>
    </div>
    <div style="font-size:12px;font-weight:600;color:var(--muted);margin-bottom:6px;">VERBATIM SOURCE EVIDENCE</div>
    <div class="quote-box">${r.verbatim_quote.replace(/</g, '<')}</div>
  `;
}

function renderConflicts() {
  const panel = document.getElementById('mainPanel');
  const list = overviewData.conflicts || [];
  if (!list.length) {
    panel.innerHTML = '<div style="padding:24px;color:var(--muted);">No multi-record property spreads detected yet.</div>';
    return;
  }
  panel.innerHTML = list.slice(0, 100).map(c => `
    <div class="conflict-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
        <strong>${c.entity} · ${c.property_name} (${c.unit_si})</strong>
        <span class="badge b-conflict">Spread ${c.rel_spread_pct}% · Consensus ${c.weighted_consensus} ${c.unit_si}</span>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
        Range: [${c.min_value}, ${c.max_value}] ${c.unit_si} · Methods: ${c.methods.join(', ')}
      </div>
      ${c.records.map(r => `
        <div class="mono" style="padding:4px 8px;background:#f8fafc;border-radius:4px;margin-bottom:4px;word-break:break-word;">
          [Q=${r.quality_score} · ${r.method}] ${r.material_raw} (${r.processing || 'n/a'}): <strong>${r.value_si} ${r.unit_si}</strong> (${r.doc_id} p.${r.page_no})
        </div>
      `).join('')}
    </div>
  `).join('');
}

function renderPapers() {
  const panel = document.getElementById('mainPanel');
  const papers = overviewData.papers || [];
  panel.innerHTML = `
    <div class="table-wrap">
      <table>
        <thead><tr><th>Document</th><th>Venue & Year</th><th>DOI / arXiv</th><th>Citations</th><th>Quality</th></tr></thead>
        <tbody>
          ${papers.map(p => `
            <tr>
              <td><strong>${p.title || p.doc_id}</strong><div class="mono" style="color:var(--muted);">${p.doc_id}</div></td>
              <td>${p.venue_name || 'Repository'} (${p.publication_year || '—'})</td>
              <td class="mono nowrap">${p.doi || p.arxiv_id || '—'}</td>
              <td class="mono nowrap">${p.cited_by_count}</td>
              <td class="nowrap">${tierBadge(p.quality_score, p.tier)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>
  `;
}

function downloadExport(fmt) {
  const params = new URLSearchParams({
    format: fmt,
    min_score: document.getElementById('scoreSlider').value,
    property: document.getElementById('propFilter').value,
  });
  window.location.href = '/api/export?' + params.toString();
}

init();
</script>
</body>
</html>
"""


def create_handler(db_path: Path):
    class MatTraceHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            store = KnowledgeGraphStore(db_path)
            try:
                if parsed.path == "/api/overview":
                    summary = store.summary()
                    papers = [dict(r) for r in store.conn.execute("SELECT * FROM papers ORDER BY quality_score DESC").fetchall()]
                    props = [r[0] for r in store.conn.execute("SELECT DISTINCT property_name FROM measurements ORDER BY property_name").fetchall()]
                    conflicts = detect_conflicts(store, group_by="system", rel_spread_threshold=0.005)
                    self._send_json({
                        "summary": summary,
                        "papers": papers,
                        "properties": props,
                        "conflicts": conflicts,
                    })
                    return

                if parsed.path == "/api/records":
                    q = (qs.get("q", [""])[0]).strip()
                    min_score = float(qs.get("min_score", ["0"])[0] or 0)
                    prop_f = (qs.get("property", [""])[0]).strip()
                    method_f = (qs.get("method", [""])[0]).strip()

                    conflict_keys = {
                        (c["entity"], c["property_name"])
                        for c in detect_conflicts(store, group_by="system", rel_spread_threshold=0.005)
                    }

                    if q:
                        raw_recs = hybrid_query(store, q, top_k_records=200, top_k_chunks=5)["records"]
                    else:
                        raw_recs = [
                            dict(r)
                            for r in store.conn.execute(
                                """SELECT m.*, p.title, p.doi, p.arxiv_id, p.publication_year, p.venue_name, p.quality_score, p.tier
                                   FROM measurements m
                                   JOIN papers p ON m.doc_id = p.doc_id
                                   WHERE p.is_retracted = 0
                                   ORDER BY p.quality_score DESC, m.system_key ASC, m.property_name ASC"""
                            ).fetchall()
                        ]

                    filtered = []
                    for r in raw_recs:
                        if float(r.get("quality_score", 0)) < min_score:
                            continue
                        if prop_f and r.get("property_name") != prop_f:
                            continue
                        if method_f and r.get("method") != method_f:
                            continue
                        r["has_conflict"] = (r.get("system_key"), r.get("property_name")) in conflict_keys
                        filtered.append(r)

                    self._send_json({"records": filtered})
                    return

                if parsed.path == "/api/export":
                    fmt = (qs.get("format", ["csv"])[0]).strip()
                    min_score = float(qs.get("min_score", ["0"])[0] or 0)
                    prop_f = (qs.get("property", [""])[0]).strip() or None
                    with tempfile.TemporaryDirectory() as tmp:
                        info = export_ml_dataset(store, Path(tmp), min_quality_score=min_score, property_filter=prop_f)
                        if fmt == "provenance":
                            fpath, ctype, fname = Path(info["provenance_path"]), "application/json", "provenance.json"
                        elif fmt == "bibtex":
                            fpath, ctype, fname = Path(info["bibtex_path"]), "application/x-bibtex", "references.bib"
                        else:
                            fpath, ctype, fname = Path(info["csv_path"]), "text/csv", "dataset.csv"
                        data = fpath.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", f"{ctype}; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self._send_json({"error": "Not found"}, status=404)
            finally:
                store.close()

    return MatTraceHandler


def run_server(db_path: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), create_handler(db_path))
    url = f"http://{host}:{port}"
    print(f"[OK] MatTrace-KG Explorer running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
