"""Step 6: Knowledge-graph Q&A (GraphRAG) over the ICMR STW graph.

retrieve(question):
  1. Candidate conditions from four signals, fused with Reciprocal Rank Fusion (RRF):
       a. vector search over Condition embeddings (name + synonyms + definition)
       b. full-text (Lucene) search over entity names / synonyms
       c. vector search over guideline statements (:Fact)  -> owning condition
       d. vector search over raw page chunks (:Chunk)      -> conditions described on that page
  2. Graph expansion: for the top conditions, pull every connected fact with provenance
     (guideline title, page, URL); facts from the best-matching guideline pages come first.
answer(question): grounded answer from Gemini that may only use the retrieved facts and must cite them.
"""
import re
from collections import defaultdict
from dataclasses import dataclass, field

from google.genai import types

from config import generate, neo4j_database, neo4j_driver
from embed import embed_query

RRF_K = 60
TOP_CONDITIONS = 3
MAX_FACT_LINES = 140

REL_LABELS = {
    "HAS_SYMPTOM": "Symptom", "HAS_SIGN": "Clinical sign", "HAS_RISK_FACTOR": "Risk factor",
    "HAS_COMPLICATION": "Complication", "REQUIRES_INVESTIGATION": "Investigation",
    "DIFFERENTIAL_DIAGNOSIS": "Differential diagnosis", "AFFECTS_GROUP": "Patient group",
    "HAS_ICD10": "ICD-10", "HAS_TREATMENT": "Drug treatment", "HAS_INTERVENTION": "Non-drug management",
    "HAS_DIAGNOSTIC_CRITERION": "Diagnostic criterion", "HAS_SEVERITY_GRADE": "Severity grade",
    "HAS_MANAGEMENT_STEP": "Management step", "HAS_RED_FLAG": "Red flag",
    "HAS_REFERRAL_CRITERION": "Referral criterion", "HAS_FOLLOW_UP": "Follow-up / discharge",
    "HAS_PREVENTION": "Prevention", "HAS_ADVICE": "Do / Don't",
}

_driver = None


def driver():
    global _driver
    if _driver is None:
        _driver = neo4j_driver()
    return _driver


def q(cypher: str, **params) -> list[dict]:
    with driver().session(database=neo4j_database()) as s:
        return [r.data() for r in s.run(cypher, **params)]


def lucene_query(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", text) if len(w) > 2]
    stop = {"what", "which", "when", "how", "the", "for", "and", "with", "dose", "dosage", "treatment", "patient",
            "patients", "management", "manage", "should", "does", "are", "is", "icmr", "guideline", "first",
            "line", "given", "give", "according", "per", "who", "why", "can", "used", "use", "child", "children",
            "adult", "adults", "drug", "drugs", "investigation", "investigations", "refer", "referral", "signs"}
    words = [w for w in words if w.lower() not in stop]
    return " OR ".join(f"{w}~1" if len(w) > 4 else w for w in words) or "none"


@dataclass
class Retrieval:
    question: str
    conditions: list[dict] = field(default_factory=list)  # ranked [{id, name, score}]
    facts: list[dict] = field(default_factory=list)       # [{condition, kind, text, page_id}]
    chunks: list[dict] = field(default_factory=list)      # raw text fallback
    pages: dict = field(default_factory=dict)             # page_id -> {title, page_no, url, specialty}
    page_rank: list[str] = field(default_factory=list)    # page_ids most relevant first


def retrieve(question: str) -> Retrieval:
    qv = embed_query(question)
    R = Retrieval(question)
    ranks: dict[str, list[int]] = defaultdict(list)
    page_votes: dict[str, float] = defaultdict(float)

    # a. condition vectors
    rows = q("CALL db.index.vector.queryNodes('condition_embedding', 10, $v) YIELD node, score "
             "RETURN node.id AS id, score", v=qv)
    for i, r in enumerate(rows):
        ranks[r["id"]].append(i)

    # b. full-text over entity names
    rows = q("CALL db.index.fulltext.queryNodes('entity_names', $t, {limit: 10}) YIELD node, score "
             "WHERE node:Condition AND EXISTS { (node)-[:DESCRIBED_IN]->() } RETURN node.id AS id, score",
             t=lucene_query(question))
    for i, r in enumerate(rows):
        ranks[r["id"]].append(i)

    # c. statement vectors -> condition
    rows = q("CALL db.index.vector.queryNodes('fact_embedding', 30, $v) YIELD node, score "
             "MATCH (c:Condition)-->(node) RETURN c.id AS id, node.page_id AS page, score ORDER BY score DESC", v=qv)
    seen_c = []
    for r in rows:
        page_votes[r["page"]] += r["score"]
        if r["id"] not in seen_c:
            seen_c.append(r["id"])
    for i, cid in enumerate(seen_c):
        ranks[cid].append(i)

    # d. chunk vectors -> conditions on that page
    rows = q("CALL db.index.vector.queryNodes('chunk_embedding', 8, $v) YIELD node, score "
             "MATCH (node)-[:CHUNK_OF]->(p:Page) OPTIONAL MATCH (c:Condition)-[:DESCRIBED_IN]->(p) "
             "RETURN node.text AS text, p.page_id AS page, score, collect(c.id) AS cids ORDER BY score DESC", v=qv)
    seen_c = []
    for r in rows:
        page_votes[r["page"]] += r["score"]
        R.chunks.append({"text": r["text"], "page_id": r["page"], "score": r["score"]})
        for cid in r["cids"]:
            if cid not in seen_c:
                seen_c.append(cid)
    for i, cid in enumerate(seen_c):
        ranks[cid].append(i)

    fused = sorted(((sum(1 / (RRF_K + r) for r in rs), cid) for cid, rs in ranks.items()), reverse=True)
    top = [cid for _, cid in fused[:TOP_CONDITIONS]]
    names = {r["id"]: r["name"] for r in q("MATCH (c:Condition) WHERE c.id IN $ids RETURN c.id AS id, c.name AS name", ids=top)}
    R.conditions = [{"id": cid, "name": names.get(cid, cid), "score": round(s, 4)} for s, cid in fused[:TOP_CONDITIONS]]

    # graph expansion
    rows = q("""
        UNWIND $ids AS cid
        MATCH (c:Condition {id: cid})-[r]->(x)
        WHERE type(r) <> 'DESCRIBED_IN' AND type(r) <> 'TREATED_WITH'
        OPTIONAL MATCH (x)-[:SOURCE]->(p:Page)
        RETURN c.id AS cid, c.name AS condition, type(r) AS rel,
               coalesce(x.text, x.name, x.code) AS text, r.purpose AS purpose,
               CASE WHEN p IS NULL THEN r.pages ELSE [p.page_id] END AS pages
        """, ids=top)
    for r in rows:
        txt = r["text"] + (f" - {r['purpose']}" if r.get("purpose") else "")
        for pid in (r["pages"] or [None]):
            R.facts.append({"cid": r["cid"], "condition": r["condition"], "kind": REL_LABELS.get(r["rel"], r["rel"]),
                            "text": txt, "page_id": pid})

    # page metadata + relevance order of pages
    pids = {f["page_id"] for f in R.facts if f["page_id"]} | {c["page_id"] for c in R.chunks}
    for r in q("MATCH (p:Page)-[:PAGE_OF]->(g:Guideline)-[:IN_SPECIALTY]->(s:Specialty) WHERE p.page_id IN $ids "
               "RETURN p.page_id AS id, g.title AS title, p.page_no AS page_no, p.url AS url, s.name AS specialty",
               ids=list(pids)):
        R.pages[r["id"]] = r
    cond_rank = {c["id"]: i for i, c in enumerate(R.conditions)}
    R.page_rank = sorted(R.pages, key=lambda p: -page_votes.get(p, 0))
    prank = {p: i for i, p in enumerate(R.page_rank)}
    R.facts.sort(key=lambda f: (cond_rank.get(f["cid"], 9), prank.get(f["page_id"], 999)))
    return R


# ---------------------------------------------------------------- generation
SYSTEM = """You are a clinical decision-support assistant for Indian healthcare workers.
Answer ONLY from the ICMR Standard Treatment Workflow (STW) knowledge provided in the context.
- Cite every clinical statement with its source tag, e.g. [S2]. Use only tags that appear in the context.
- Quote doses, thresholds and durations exactly as given.
- If the context does not contain the answer, say clearly that the retrieved ICMR STWs do not cover it
  and do not guess or use outside knowledge.
- Be concise and structured (short headings / bullet points). End with the line:
  "Source: ICMR Standard Treatment Workflows - verify with the original document before clinical use." """


def build_context(R: Retrieval) -> tuple[str, list[dict]]:
    tags, sources = {}, []

    def tag(pid):
        if pid not in tags and pid in R.pages:
            tags[pid] = f"S{len(tags) + 1}"
            sources.append({"tag": tags[pid], **R.pages[pid]})
        return tags.get(pid, "")

    lines, by_cond = [], defaultdict(list)
    for f in R.facts[:MAX_FACT_LINES]:
        by_cond[f["condition"]].append(f)
    for cond, facts in by_cond.items():
        lines.append(f"\n## Condition: {cond}")
        for f in facts:
            t = tag(f["page_id"]) if f["page_id"] else ""
            lines.append(f"- {f['kind']}: {f['text']}" + (f" [{t}]" if t else ""))
    lines.append("\n## Raw guideline text excerpts (layout may be scrambled)")
    for c in R.chunks[:4]:
        lines.append(f"[{tag(c['page_id'])}] {c['text'][:900]}")
    src = "\n".join(f"[{s['tag']}] {s['title']} (ICMR STW, {s['specialty']}), page {s['page_no']}" for s in sources)
    return f"Sources:\n{src}\n\nKnowledge graph facts:{chr(10).join(lines)}", sources


def answer(question: str, models: list[str] | None = None) -> dict:
    R = retrieve(question)
    context, sources = build_context(R)
    resp = generate(f"Context:\n{context}\n\nQuestion: {question}", models=models,
                    system_instruction=SYSTEM, temperature=0.1,
                    thinking_config=types.ThinkingConfig(thinking_budget=1024))
    text = resp.text or ""
    cited = set(re.findall(r"\[(S\d+)\]", text))
    used = [s for s in sources if s["tag"] in cited] or sources[:3]
    return {"question": question, "answer": text, "sources": used, "all_sources": sources,
            "conditions": R.conditions, "retrieval": R, "model": getattr(resp, "model_version", None)}


if __name__ == "__main__":
    import sys
    qn = " ".join(sys.argv[1:]) or "What is the fluid management for dengue shock in children?"
    out = answer(qn)
    print("Matched conditions:", [c["name"] for c in out["conditions"]])
    print(out["answer"])
    print("\nSources:")
    for s in out["sources"]:
        print(f"  [{s['tag']}] {s['title']} p{s['page_no']} - {s['url']}")
