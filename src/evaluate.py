"""Step 7: evaluation.

  python evaluate.py make --n 60     # build eval/questions.json (one question per sampled guideline)
  python evaluate.py run             # run the pipeline on every question -> eval/results.json + summary

Question generation: for a random sample of guidelines, Gemini reads one page of
clinical content and writes a realistic clinician question answerable from that page,
plus 2-4 key points the correct answer must contain. Each question therefore has a
known gold guideline.

Metrics
  guideline Hit@1 : the top-ranked retrieved page belongs to the gold guideline
  guideline Hit@3 : gold guideline is among the top-3 retrieved pages
  cited           : the generated answer cites the gold guideline
  answer score    : LLM judge (0 = wrong/unsupported, 1 = partially correct, 2 = correct & complete)
"""
import argparse
import os
import json
import random
import sys
import time

from google.genai import types
from pydantic import BaseModel

from config import EXTRACT_DIR, PAGES_FILE, ROOT, generate, read_jsonl

EVAL_DIR = ROOT / "eval"
# question writing / judging prefer a different model family than the answer model (gemini-2.5-flash)
JUDGE_MODELS = [m.strip() for m in os.getenv("EVAL_JUDGE_MODELS", "gemini-3.5-flash,gemini-3.6-flash,gemini-2.5-flash").split(",")]
ANSWER_MODELS_EVAL = [m.strip() for m in os.getenv("EVAL_ANSWER_MODELS", "").split(",") if m.strip()] or None


class QItem(BaseModel):
    question: str
    key_points: list[str]


class Judge(BaseModel):
    score: int
    reason: str


def make(n: int, seed: int = 7, doc_type: str = "STW", per_doc: int = 1, append: bool = False) -> None:
    """Sample gold pages and let Gemini write one question per page.
    STWs: the richest page of `n` random STW documents.
    Clinical guidelines: up to `per_doc` random content-rich pages from every guideline document."""
    pages = {p["page_id"]: p for p in read_jsonl(PAGES_FILE)}
    by_doc: dict[str, list[tuple[int, dict]]] = {}
    for f in EXTRACT_DIR.glob("*.json"):
        ex = json.loads(f.read_text(encoding="utf-8"))
        p = pages.get(ex["page_id"])
        if not p or not ex["conditions"] or p.get("doc_type", "STW") != doc_type:
            continue
        if "(all)" in p["doc_title"].lower() or "complete manual" in p["doc_title"].lower():
            continue
        size = sum(len(v) for c in ex["conditions"] for v in c.values() if isinstance(v, list))
        by_doc.setdefault(p["source_url"], []).append((size, p))
    rng = random.Random(seed)
    cands = []
    for url, lst in by_doc.items():
        lst.sort(key=lambda x: -x[0])
        if per_doc == 1:
            cands.append(lst[0][1])
        else:
            rich = [p for size, p in lst if size >= 15] or [lst[0][1]]
            cands += rng.sample(rich, min(per_doc, len(rich)))
    rng.shuffle(cands)
    cands = cands[:n]

    path = EVAL_DIR / "questions.json"
    out = json.loads(path.read_text(encoding="utf-8")) if append and path.exists() else []
    for p in cands:
        prompt = (
            "You are writing an evaluation set for a clinical Q&A system over official ICMR treatment guidelines.\n"
            "Read this guideline page and write ONE realistic question a doctor or nurse might ask that is answered "
            "specifically by this page (e.g. a dose, a referral criterion, a red flag, a first-line drug, an "
            "investigation, a diagnostic threshold). Phrase it naturally, as a clinician would; do NOT mention the "
            "document title, page, 'STW' or 'guideline'. Then list 2-4 short key points that a correct answer must "
            "contain, taken verbatim-ish from the page.\n\n"
            f"Guideline: {p['doc_title']} ({p['specialty']})\n---\n{p['text'][:12000]}")
        try:
            r = generate(prompt, models=JUDGE_MODELS, response_mime_type="application/json", response_schema=QItem,
                         temperature=0.7)
            item = r.parsed
        except Exception as e:
            print("skip:", str(e)[:120])
            continue
        out.append({"question": item.question, "key_points": item.key_points, "gold_title": p["doc_title"],
                    "gold_url": p["source_url"], "gold_page_id": p["page_id"], "specialty": p["specialty"],
                    "doc_type": doc_type})
        print(f"[{len(out)}] {p['doc_title'][:50]}: {item.question}", flush=True)
    EVAL_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def judge(client, item: dict, answer_text: str) -> Judge:
    prompt = (
        "Grade the ANSWER to a clinical question against the REFERENCE KEY POINTS taken from the official ICMR guideline.\n"
        "score 2 = contains the key points correctly with no contradicting/unsafe content; "
        "1 = partially correct or missing important points; 0 = wrong, contradicts the reference, or says it cannot answer.\n"
        f"QUESTION: {item['question']}\nREFERENCE KEY POINTS: {json.dumps(item['key_points'])}\nANSWER:\n{answer_text}")
    r = generate(prompt, models=JUDGE_MODELS, response_mime_type="application/json", response_schema=Judge,
                 temperature=0)
    return r.parsed


def run() -> None:
    from qa import answer

    items = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    client = None
    results = []
    for i, it in enumerate(items, 1):
        for attempt in range(4):
            try:
                out = answer(it["question"], models=ANSWER_MODELS_EVAL)
                R = out["retrieval"]
                ranked_urls = []
                for pid in R.page_rank:
                    u = R.pages[pid]["url"].split("#")[0]
                    if u not in ranked_urls:
                        ranked_urls.append(u)
                j = judge(client, it, out["answer"])
                break
            except Exception as e:
                print("  retry", str(e)[:120])
                time.sleep(20 * (attempt + 1))
        else:
            continue
        res = {**it,
               "hit1": ranked_urls[:1] == [it["gold_url"]],
               "hit3": it["gold_url"] in ranked_urls[:3],
               "cited": any(s["url"].split("#")[0] == it["gold_url"] for s in out["sources"]),
               "answer_score": j.score, "judge_reason": j.reason,
               "retrieved": [R.pages[p]["title"] for p in R.page_rank[:3]],
               "matched_conditions": [c["name"] for c in out["conditions"]],
               "answer": out["answer"], "answer_model": out.get("model")}
        results.append(res)
        print(f"[{i}/{len(items)}] hit1={res['hit1']} hit3={res['hit3']} cited={res['cited']} "
              f"score={j.score} | {it['gold_title']}", flush=True)

    n = len(results)
    summary = {
        "questions": n,
        "guideline_hit@1": round(sum(r["hit1"] for r in results) / n, 3),
        "guideline_hit@3": round(sum(r["hit3"] for r in results) / n, 3),
        "answer_cites_gold_guideline": round(sum(r["cited"] for r in results) / n, 3),
        "answer_fully_correct (score=2)": round(sum(r["answer_score"] == 2 for r in results) / n, 3),
        "answer_at_least_partial (score>=1)": round(sum(r["answer_score"] >= 1 for r in results) / n, 3),
        "mean_answer_score (0-2)": round(sum(r["answer_score"] for r in results) / n, 3),
    }
    from collections import Counter
    summary["answer_models"] = dict(Counter(r.get("answer_model") or "?" for r in results))
    summary["judge_models"] = JUDGE_MODELS
    for dt in ("STW", "Clinical guideline"):
        sub = [r for r in results if r.get("doc_type", "STW") == dt]
        if sub:
            summary[f"[{dt}] questions"] = len(sub)
            summary[f"[{dt}] hit@1"] = round(sum(r["hit1"] for r in sub) / len(sub), 3)
            summary[f"[{dt}] hit@3"] = round(sum(r["hit3"] for r in sub) / len(sub), 3)
            summary[f"[{dt}] fully correct"] = round(sum(r["answer_score"] == 2 for r in sub) / len(sub), 3)
    (EVAL_DIR / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2,
                                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--doc-type", default="STW", choices=["STW", "Clinical guideline"])
    ap.add_argument("--per-doc", type=int, default=1)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    make(a.n, doc_type=a.doc_type, per_doc=a.per_doc, append=a.append) if a.cmd == "make" else run()
    sys.exit(0)
