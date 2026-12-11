from __future__ import annotations
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from mattrace.kg.store import KnowledgeGraphStore
from mattrace.ui.server import create_handler
from tests.test_kg_rag import _seed_doc


def test_ui_api_endpoints(tmp_path: Path):
    parsed = tmp_path / "parsed"
    _seed_doc(parsed, "doc_a", score=84.0, val=950.0, method="Experimental")
    _seed_doc(parsed, "doc_b", score=40.0, val=1020.0, method="DFT")

    db = tmp_path / "ui.db"
    store = KnowledgeGraphStore(db)
    store.ingest_directory(parsed)
    store.close()

    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(db))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        base = f"http://127.0.0.1:{port}"
        ov = json.loads(urllib.request.urlopen(f"{base}/api/overview").read().decode("utf-8"))
        assert ov["summary"]["active_papers"] == 2
        assert len(ov["conflicts"]) == 1

        recs = json.loads(urllib.request.urlopen(f"{base}/api/records?min_score=70").read().decode("utf-8"))
        assert len(recs["records"]) == 1
        assert recs["records"][0]["doc_id"] == "doc_a"
        assert recs["records"][0]["has_conflict"] is True

        csv_txt = urllib.request.urlopen(f"{base}/api/export?format=csv").read().decode("utf-8")
        assert "canonical_formula" in csv_txt and "Co0.25Fe0.25Ni0.25Pd0.25" in csv_txt
    finally:
        server.shutdown()
        server.server_close()
