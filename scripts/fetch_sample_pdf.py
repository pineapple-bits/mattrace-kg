from __future__ import annotations
import argparse
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


def fetch_pdf(out_dir: Path, arxiv_id: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not arxiv_id:
        q = 'all:"high-entropy alloy" AND all:"Curie temperature"'
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 1})
        req = urllib.request.Request(url, headers={"User-Agent": "MatTrace-KG/0.1"})
        root = ET.fromstring(urllib.request.urlopen(req, timeout=30).read())
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entry = root.find("a:entry", ns)
        if entry is None:
            raise RuntimeError("No arXiv entries found.")
        arxiv_id = entry.findtext("a:id", "", ns).rstrip("/").split("/")[-1]
        print("Found:", " ".join(entry.findtext("a:title", "", ns).split()), f"(arXiv:{arxiv_id})")
    dest = out_dir / f"arxiv_{arxiv_id}.pdf"
    req = urllib.request.Request(f"https://arxiv.org/pdf/{arxiv_id}.pdf", headers={"User-Agent": "MatTrace-KG/0.1"})
    dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    print(f"Saved {dest} ({dest.stat().st_size / 1024:.1f} KB)")
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arxiv-id", default=None)
    ap.add_argument("--out", default="data/raw_pdfs")
    args = ap.parse_args()
    fetch_pdf(Path(args.out), args.arxiv_id)
