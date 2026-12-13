"""Step 3: LLM-based knowledge extraction, one guideline page at a time.

For each unique page we send Gemini the page text AND a rendered image of the page
(STWs are flowcharts; the image preserves which box leads to which) and ask for
JSON that follows the Pydantic schema below. Results are cached per page in
data/extracted/<page_id>.json, so the script can be stopped and resumed.
"""
import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pymupdf
from google.genai import types
from pydantic import BaseModel, Field

from config import EXTRACT_DIR, PAGES_FILE, ROOT, DailyQuotaExhausted, generate, read_jsonl


# ---------------------------------------------------------------- schema
class Treatment(BaseModel):
    drug: str = Field(description="Generic drug name only, e.g. 'amoxicillin'. Empty if non-drug.")
    dose: str = Field(default="", description="Dose exactly as written, e.g. '15 mg/kg' or '500 mg'")
    route: str = Field(default="", description="oral / IV / IM / inhaled / topical / SC etc.")
    frequency: str = Field(default="", description="e.g. 'every 6 hours', 'BD'")
    duration: str = Field(default="", description="e.g. '5 days'")
    line_of_therapy: str = Field(default="", description="first-line / second-line / alternative / adjunct / rescue, if stated")
    indication: str = Field(default="", description="Clinical situation / severity / stage when this treatment applies")
    patient_group: str = Field(default="", description="adults / children / neonates / pregnant women / elderly, if specified")
    notes: str = Field(default="", description="Contraindications, cautions, monitoring, max dose")


class Investigation(BaseModel):
    name: str
    purpose: str = Field(default="", description="Why / when it is ordered")


class Condition(BaseModel):
    name: str = Field(description="Canonical disease/condition name, e.g. 'Dengue fever'")
    icd10: str = Field(default="", description="ICD-10 code if printed on the page")
    synonyms: list[str] = Field(default_factory=list)
    patient_groups: list[str] = Field(default_factory=list, description="Populations this workflow targets")
    definition: str = Field(default="", description="One-sentence definition or case definition if given")
    symptoms: list[str] = Field(default_factory=list)
    clinical_signs: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)
    differential_diagnoses: list[str] = Field(default_factory=list, description="Condition names to rule out")
    diagnostic_criteria: list[str] = Field(default_factory=list, description="Criteria/thresholds for diagnosis or classification")
    severity_classification: list[str] = Field(default_factory=list, description="Grades/stages and how they are defined")
    investigations: list[Investigation] = Field(default_factory=list)
    treatments: list[Treatment] = Field(default_factory=list)
    non_drug_management: list[str] = Field(default_factory=list, description="Procedures, surgery, fluids, diet, counselling, lifestyle")
    management_steps: list[str] = Field(default_factory=list, description="Ordered steps of the workflow, each a self-contained sentence")
    red_flags: list[str] = Field(default_factory=list, description="Danger/warning signs")
    referral_criteria: list[str] = Field(default_factory=list, description="When to refer / admit / escalate")
    complications: list[str] = Field(default_factory=list)
    follow_up: list[str] = Field(default_factory=list, description="Monitoring, follow-up, discharge criteria")
    prevention: list[str] = Field(default_factory=list)
    dos_and_donts: list[str] = Field(default_factory=list, description="Explicit do / do-not advice")


class PageExtraction(BaseModel):
    conditions: list[Condition] = Field(default_factory=list)


PROMPT = """You are a clinical knowledge engineer building a knowledge graph from official
Indian Council of Medical Research (ICMR) Standard Treatment Workflows and clinical guidelines.

Document: "{title}"  ({doc_type}; specialty: {specialty}; page {page_no})

Extract EVERY clinically meaningful fact on this page into the JSON schema.
Rules:
- Use ONLY information present on this page. Never add outside medical knowledge.
- One entry per distinct condition the page gives guidance for (usually one; a page may cover several sub-conditions).
- Keep doses, thresholds, and numbers EXACTLY as printed.
- Each list item must be short and self-contained (understandable without the page).
- Use generic drug names; split combination regimens into one treatment per drug.
- The image shows the page layout (flowcharts, tables); use it to recover which step / severity / patient group
  each treatment belongs to.
- If the page has no clinical guidance (e.g. contributors list, foreword, table of contents, index, references,
  evidence tables without recommendations), return an empty "conditions" list.

Page text (reading order may be scrambled for flowcharts and tables):
---
{text}
---"""


# ---------------------------------------------------------------- worker
# STW flowcharts need gemini-2.5-flash (lite models lose flowchart structure - all STWs are already extracted with it);
# narrative clinical-guideline pages extract equally well with gemini-3.5-flash-lite (tested), which has its own daily quota.
EXTRACT_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]


REF_PATTERNS = [r"\bet al\b", r"\b(19|20)\d{2}\s*[;:]\s*\d+", r"\bdoi\b", r"\bPMID\b", r"\bJ\s+[A-Z][a-z]+\b"]


def looks_like_references(text: str) -> bool:
    """Cheap pre-filter: bibliography pages are skipped without an LLM call."""
    hits = sum(len(re.findall(p, text)) for p in REF_PATTERNS)
    return hits >= 12 and hits / max(1, len(text) / 1000) >= 3  # dense citation markers


def render_page(file: str, page_no: int) -> bytes:
    doc = pymupdf.open(ROOT / file)
    pix = doc[page_no - 1].get_pixmap(dpi=110)
    return pix.tobytes("png")


def extract_page(rec: dict, use_image: bool = True, max_retries: int = 6) -> dict:
    prompt = PROMPT.format(title=rec["doc_title"], specialty=rec["specialty"], doc_type=rec.get("doc_type", "STW"),
                           page_no=rec["page_no"], text=rec["text"][:30000])
    parts = [prompt]
    if use_image:
        parts.append(types.Part.from_bytes(data=render_page(rec["file"], rec["page_no"]), mime_type="image/png"))
    delay = 5.0
    for attempt in range(max_retries):
        try:
            # model fallback chain + 429 handling live in config.generate
            resp = generate(parts, models=EXTRACT_MODELS, response_mime_type="application/json",
                            response_schema=PageExtraction, temperature=0.0,
                            thinking_config=types.ThinkingConfig(thinking_budget=1024))
            parsed = resp.parsed if resp.parsed is not None else PageExtraction.model_validate_json(resp.text)
            out = parsed.model_dump()
            out["model"] = getattr(resp, "model_version", None)
            return out
        except DailyQuotaExhausted:
            raise
        except Exception as e:  # malformed JSON, all models busy, transient errors
            msg = str(e)
            if attempt == max_retries - 1:
                raise
            wait = delay * (2 ** attempt) + random.uniform(0, 2)
            print(f"  retry {attempt + 1} for {rec['page_id']} in {wait:.0f}s: {msg[:120]}", flush=True)
            time.sleep(wait)


def process(rec: dict) -> tuple[str, str]:
    out = EXTRACT_DIR / f"{rec['page_id']}.json"
    if out.exists():
        return rec["page_id"], "cached"
    if looks_like_references(rec["text"]):
        result = {"conditions": [], "skipped": "reference list"}
    else:
        result = extract_page(rec)
    payload = {"page_id": rec["page_id"], "doc_title": rec["doc_title"], "specialty": rec["specialty"],
               "source_url": rec["source_url"], "page_no": rec["page_no"], **result}
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    n = len(result["conditions"])
    return rec["page_id"], f"ok ({n} condition{'s' if n != 1 else ''})"


# Order in which documents are extracted when the daily free-tier budget may not cover everything:
# STWs first, then guidelines from most to least treatment-dense.
DOC_PRIORITY = ["Carbapenem", "Candida", "Malaria", "Rickettsial", "Celiac", "Antimicrobial Use",
                "Type 2 Diabetes", "Index-TB", "INOSA", "Type 1 Diabetes"]


def doc_rank(p: dict) -> tuple:
    if p.get("doc_type", "STW") == "STW":
        return (0, 0, p["page_no"])
    for i, key in enumerate(DOC_PRIORITY):
        if key.lower() in p["doc_title"].lower():
            return (1, i, p["page_no"])
    return (2, 0, p["page_no"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only process the first N pages (for testing)")
    ap.add_argument("--max-calls", type=int, default=0, help="stop after N new pages (keeps quota for Q&A)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    pages = sorted(read_jsonl(PAGES_FILE), key=doc_rank)
    if args.limit:
        pages = pages[: args.limit]
    todo = [p for p in pages if not (EXTRACT_DIR / f"{p['page_id']}.json").exists()]
    if args.max_calls:
        todo = todo[: args.max_calls]
    print(f"{len(pages)} pages, {len(pages) - len(todo)} cached/skipped, {len(todo)} to extract "
          f"with {args.workers} workers", flush=True)

    failed, stopped = 0, False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, p): p for p in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            try:
                pid, status = fut.result()
                print(f"[{i}/{len(todo)}] {p['doc_title'][:50]} p{p['page_no']}: {status}", flush=True)
            except DailyQuotaExhausted as e:
                if not stopped:
                    stopped = True
                    print(f"STOPPING: {e}. Re-run after the daily reset; finished pages are cached.", flush=True)
                    for f in futures:
                        f.cancel()
            except Exception as e:
                failed += 1
                print(f"[{i}/{len(todo)}] FAILED {p['doc_title'][:50]} p{p['page_no']}: {str(e)[:200]}", flush=True)
    print(f"done; failed={failed}; stopped_for_quota={stopped}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
