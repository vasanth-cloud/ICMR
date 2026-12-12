"""Step 1: collect and download official ICMR Standard Treatment Workflow (STW) PDFs.

Source page: https://www.icmr.gov.in/standard-treatment-workflows-stws
Writes:
  data/raw/stw/*.pdf        - the PDFs
  data/manifest.json        - one record per PDF: title, specialty, volume, url, local path
"""
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, quote, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "stw"
MANIFEST = ROOT / "data" / "manifest.json"
STW_PAGE = "https://www.icmr.gov.in/standard-treatment-workflows-stws"
HEADERS = {"User-Agent": "Mozilla/5.0 (research-pipeline)"}


def safe_url(url: str) -> str:
    """Percent-encode spaces etc. in the path component."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=quote(parts.path)))


def nearest_heading(tag) -> str:
    h = tag.find_previous(["h1", "h2", "h3", "h4", "h5"])
    return h.get_text(" ", strip=True) if h else ""


def specialty_of(tag) -> str:
    """Each specialty is a Bootstrap card: header text + a collapsible table of PDFs."""
    card = tag.find_parent("div", class_="card")
    if not card:
        return ""
    collapse = card.find("div", class_="collapse")
    full = card.get_text(" ", strip=True)
    inner = collapse.get_text(" ", strip=True) if collapse else ""
    header = full.replace(inner, "").strip() if inner else full[:80]
    return re.sub(r"\s+", " ", header)[:80]


def collect_links() -> list[dict]:
    html = requests.get(STW_PAGE, headers=HEADERS, timeout=60).text
    soup = BeautifulSoup(html, "html.parser")
    seen, records = set(), []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href.lower().endswith(".pdf"):
            continue
        url = urljoin(STW_PAGE, href)
        # the page header/footer also links news items, notices, etc. - keep only STW uploads
        if url in seen or "/uploads/STWs/" not in url:
            continue
        seen.add(url)
        # table layout: | Sr. No. | Title | (size) Download |
        row = a.find_parent("tr")
        cells = [c.get_text(" ", strip=True) for c in row.find_all("td")] if row else []
        title = cells[1] if len(cells) >= 3 else a.get_text(" ", strip=True)
        title = re.sub(r"\s+", " ", title).strip() or Path(url).stem
        if re.fullmatch(r"(\(.*\))?\s*(download|view( document)?)?", title, re.I) or title == Path(url).stem:
            vol = nearest_heading(a)
            title = f"ICMR {vol} (complete manual)" if vol else Path(url).stem
        records.append({
            "title": title,
            "specialty": specialty_of(a) or nearest_heading(a) or "General",
            "volume": nearest_heading(a),
            "url": url,
            "is_combined": "(all)" in title.lower() or "_all" in url.lower() or "all.pdf" in url.lower(),
        })
    return records


def download(records: list[dict], folder: Path = RAW) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(records, 1):
        fname = Path(urlsplit(r["url"]).path).name.replace(" ", "_")
        dest = folder / fname
        r["file"] = str(dest.relative_to(ROOT)).replace("\\", "/")
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        try:
            resp = requests.get(safe_url(r["url"]), headers=HEADERS, timeout=120)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            dest.write_bytes(resp.content)
            print(f"[{i}/{len(records)}] ok   {fname}")
        except Exception as e:
            r["error"] = str(e)[:200]
            print(f"[{i}/{len(records)}] FAIL {fname}: {e}")
        time.sleep(0.3)


# ---------------------------------------------------------------- other ICMR clinical guidelines
GUIDELINES_PAGE = "https://www.icmr.gov.in/guidelines"
GUIDELINE_RAW = ROOT / "data" / "raw" / "guidelines"
# Only documents that give diagnosis / treatment guidance for patients. Ethics, laboratory SOPs,
# surveillance reports, policies and older superseded editions are deliberately excluded.
CLINICAL_GUIDELINES = [
    r"^2019-Treatment Guidelines for Antimicrobial Use",  # the 2022 file on the site is only a cover image
    r"Carbapenem Resistant",
    r"Candida Auris Advisory",
    r"Diagnosis and Management of Celiac Disease",
    r"Rickettsial diseases",
    r"Management of Type 1 Diabetes",
    r"Management of Type 2 Diabetes",
    r"Consensus and Evidence Based INOSA GUIDELINES",
    r"Drug policy for p\.falciparum",
    r"^Guidelines$",  # Index-TB guidelines (section 'Index TB Guidelines')
]


def collect_guideline_links(patterns=CLINICAL_GUIDELINES) -> list[dict]:
    html = requests.get(GUIDELINES_PAGE, headers=HEADERS, timeout=60).text
    soup = BeautifulSoup(html, "html.parser")
    seen, records = set(), []
    for a in soup.find_all("a", href=True):
        url = urljoin(GUIDELINES_PAGE, a["href"].strip())
        if not url.lower().endswith(".pdf") or url in seen:
            continue
        row = a.find_parent("tr")
        cells = [c.get_text(" ", strip=True) for c in row.find_all("td")] if row else []
        title = re.sub(r"\s+", " ", cells[1] if len(cells) >= 3 else "").strip()
        section = specialty_of(a)
        if not title or not any(re.search(p, title, re.I) for p in patterns):
            continue
        if title == "Guidelines":
            title = "Index-TB Guidelines for Extra-pulmonary Tuberculosis"
        seen.add(url)
        records.append({"title": title, "specialty": section or "Clinical guidelines", "volume": "",
                        "url": url, "is_combined": False, "doc_type": "Clinical guideline"})
    return records


if __name__ == "__main__":
    recs = collect_links()
    for r in recs:
        r["doc_type"] = "STW"
    print(f"found {len(recs)} STW PDF links")
    download(recs)
    guides = collect_guideline_links()
    print(f"found {len(guides)} clinical guideline PDFs: {[g['title'][:50] for g in guides]}")
    download(guides, GUIDELINE_RAW)
    recs += guides
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for r in recs if "error" not in r)
    print(f"downloaded {ok}/{len(recs)}; manifest -> {MANIFEST}")
