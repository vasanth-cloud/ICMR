"""Step 2: turn downloaded PDFs into de-duplicated page records.

Combined "(All)" and volume PDFs repeat pages that also exist as individual STWs,
so each page is keyed by a hash of its normalised text and kept only once
(the copy from the most specific, i.e. shortest, PDF wins).

Writes data/pages.jsonl with one JSON object per unique page:
  page_id, doc_title, specialty, source_url, file, page_no, text
"""
import hashlib
import json
import re

import pymupdf

from config import MANIFEST, PAGES_FILE, ROOT

MIN_CHARS = 150  # cover pages, blank pages, index pages with almost no content are skipped


def normalise(text: str) -> str:
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("–", "-").replace("—", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def page_key(text: str) -> str:
    squashed = re.sub(r"\W+", "", text.lower())
    return hashlib.sha1(squashed.encode()).hexdigest()[:16]


NEAR_DUP = 0.6  # share of word 3-grams of the smaller page found in an already-kept page


def shingles(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def priority(m: dict) -> int:
    """Individual STWs first, then other clinical guidelines, then combined '(All)' / complete-manual PDFs,
    so a page shared by several PDFs is attributed to the most specific document."""
    if m.get("is_combined") or "complete manual" in m["title"].lower():
        return 2
    return 1 if m.get("doc_type") == "Clinical guideline" else 0


def main() -> None:
    manifest = [m for m in json.loads(MANIFEST.read_text(encoding="utf-8")) if "error" not in m]
    manifest.sort(key=lambda m: (priority(m), pymupdf.open(ROOT / m["file"]).page_count))

    seen: set[str] = set()
    kept_sh: list[set[str]] = []
    index: dict[str, list[int]] = {}
    out, dupes, near, short = [], 0, 0, 0
    for m in manifest:
        doc = pymupdf.open(ROOT / m["file"])
        for i, page in enumerate(doc, 1):
            text = normalise(page.get_text())
            if len(text) < MIN_CHARS:
                short += 1
                continue
            key = page_key(text)
            if key in seen:
                dupes += 1
                continue
            # near-duplicates: the complete-manual PDFs re-typeset the same STW pages, so their
            # text layer differs slightly and the exact hash misses them
            sh = shingles(text)
            overlap: dict[int, int] = {}
            for g in sh:
                for j in index.get(g, ()):
                    overlap[j] = overlap.get(j, 0) + 1
            if any(c / max(1, min(len(sh), len(kept_sh[j]))) >= NEAR_DUP for j, c in overlap.items()):
                near += 1
                continue
            seen.add(key)
            for g in sh:
                index.setdefault(g, []).append(len(kept_sh))
            kept_sh.append(sh)
            out.append({
                "page_id": key,
                "doc_title": m["title"],
                "specialty": m["specialty"],
                "doc_type": m.get("doc_type", "STW"),
                "source_url": m["url"],
                "file": m["file"],
                "page_no": i,
                "text": text,
            })

    with PAGES_FILE.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"unique pages: {len(out)} | exact duplicates skipped: {dupes} | near-duplicates skipped: {near} "
          f"| near-empty skipped: {short}")
    print(f"total characters: {sum(len(r['text']) for r in out):,}")


if __name__ == "__main__":
    main()
