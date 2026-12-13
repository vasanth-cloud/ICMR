"""Step 4: turn per-page extractions into a clean property graph (nodes + relationships).

Graph model
-----------
Shared entities (one node per real-world thing, merged across all guidelines):
    Specialty, Guideline, Page, Condition, ICD10, Symptom, ClinicalSign, RiskFactor,
    Investigation, Drug, PatientGroup, Complication
Guideline statements (one node per statement, always tied to the page it came from;
they also carry the extra label :Fact and a `text` property used for vector search):
    Treatment, Intervention, DiagnosticCriterion, SeverityGrade, ManagementStep,
    RedFlag, ReferralCriterion, FollowUp, Prevention, Advice
Raw text:
    Chunk (overlapping windows of page text, for vector fallback retrieval)

Main relationships
    (Guideline)-[:IN_SPECIALTY]->(Specialty)
    (Page)-[:PAGE_OF]->(Guideline)        (Chunk)-[:CHUNK_OF]->(Page)
    (Condition)-[:DESCRIBED_IN]->(Page)    (Condition)-[:HAS_ICD10]->(ICD10)
    (Condition)-[:HAS_SYMPTOM|HAS_SIGN|HAS_RISK_FACTOR|HAS_COMPLICATION|REQUIRES_INVESTIGATION|
                 AFFECTS_GROUP|DIFFERENTIAL_DIAGNOSIS]->(...)     (each with page_id provenance)
    (Condition)-[:HAS_TREATMENT|HAS_INTERVENTION|HAS_RED_FLAG|HAS_REFERRAL_CRITERION|...]->(Fact)
    (Treatment)-[:USES_DRUG]->(Drug)       (Treatment)-[:FOR_GROUP]->(PatientGroup)
    (Fact)-[:SOURCE]->(Page)

Writes data/graph/nodes.jsonl and data/graph/rels.jsonl
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict

from rapidfuzz import fuzz
from rapidfuzz.process import cdist

from config import DATA, EXTRACT_DIR, MANIFEST, PAGES_FILE, read_jsonl

GRAPH_DIR = DATA / "graph"
CHUNK_SIZE, CHUNK_OVERLAP = 900, 150

# ---------------------------------------------------------------- normalisation
DRUG_NOISE = re.compile(r"\b(tab|tabs|tablet|tablets|inj|injection|syp|syrup|cap|capsule|capsules|oral|iv|im)\b\.?", re.I)


def clean(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip(" .,;:-•*•\t")
    return s


# British -> American spellings and common variant spellings seen in the guidelines
SPELLING = [(r"sulph", "sulf"), (r"amoxycillin", "amoxicillin"), (r"mycin\b", "micin"), (r"aemia", "emia"),
            (r"haem", "hem"), (r"oedema", "edema"), (r"oesoph", "esoph"), (r"paediatric", "pediatric"),
            (r"tubercular", "tuberculous"), (r"ae", "e"), (r"oe", "e")]
STOPWORDS = {"of", "in", "the", "and", "or", "with", "a", "an", "to", "for"}


def key_of(s: str) -> str:
    """Matching key for entity resolution (the display name keeps the original wording).
    'ECG (12 lead)' == '12 lead ECG', 'Pain in abdomen' == 'Pain abdomen', 'X-rays' == 'X-ray',
    'Community acquired pneumonia (CAP)' == 'Community acquired pneumonia', 'Amoxycillin' == 'Amoxicillin'.
    Numbers are kept, so 'type 1' and 'type 2' never collide."""
    s = clean(s)
    s = re.sub(r"\(\s*[A-Z]{2,6}\s*\)", " ", s)          # trailing acronym in brackets
    s = s.lower()
    for pat, rep in SPELLING:
        s = re.sub(pat, rep, s)
    words = re.findall(r"[a-z0-9]+", s)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    words = [w for w in words if w not in STOPWORDS]
    return " ".join(sorted(words))


def drug_key(s: str) -> str:
    return key_of(DRUG_NOISE.sub(" ", clean(s).lower()))


GROUP_RULES = [
    (r"\bhiv\b|plhiv", "People living with HIV"),
    (r"immuno(suppress|compromis)|transplant|hsct|\bbmt\b|neutropeni", "Immunocompromised"),
    (r"\bicu\b|critically ill|intensive care", "Critically ill / ICU"),
    (r"neonat|newborn", "Neonates"),
    (r"infan", "Infants"),
    (r"child|paediatric|pediatric|kid", "Children"),
    (r"adolescen", "Adolescents"),
    (r"pregnan|antenatal|obstetric", "Pregnant women"),
    (r"elder|geriatric|older", "Elderly"),
    (r"adult", "Adults"),
    (r"women|female", "Women"),
    (r"\bmen\b|\bmale", "Men"),
]


def patient_group(s: str) -> str | None:
    s = clean(s)
    if not s:
        return None
    for pat, name in GROUP_RULES:
        if re.search(pat, s, re.I):
            return name
    return None


def hid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- fuzzy entity resolution
def resolve(variants: Counter, threshold: int = 93) -> dict[str, str]:
    """Map every key to a canonical key by fuzzy-clustering near-duplicates
    ('paracetamol' / 'paracetomol', 'chest x-ray' / 'chest xray')."""
    keys = sorted(variants, key=lambda k: -variants[k])
    if len(keys) < 2:
        return {k: k for k in keys}
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    scores = cdist(keys, keys, scorer=fuzz.ratio, score_cutoff=threshold, workers=-1)
    for i in range(len(keys)):
        for j in scores[i].nonzero()[0]:
            if j <= i:
                continue
            a, b = keys[i], keys[j]
            # short strings and strings differing in digits are never merged ("type 1" vs "type 2")
            if min(len(a), len(b)) < 6 or re.sub(r"\D", "", a) != re.sub(r"\D", "", b):
                continue
            parent[find(j)] = find(i)
    # canonical = most frequent member (keys are sorted by frequency, roots are lowest index)
    return {k: keys[find(i)] for i, k in enumerate(keys)}


# ---------------------------------------------------------------- builder
class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.rels: dict[tuple, dict] = {}

    def node(self, nid: str, label: str, **props) -> str:
        if nid not in self.nodes:
            self.nodes[nid] = {"id": nid, "label": label, **{k: v for k, v in props.items() if v not in (None, "", [])}}
        return nid

    def rel(self, src: str, typ: str, dst: str, **props) -> None:
        k = (src, typ, dst)
        if k not in self.rels:
            self.rels[k] = {"src": src, "type": typ, "dst": dst, "pages": []}
        pid = props.pop("page_id", None)
        if pid and pid not in self.rels[k]["pages"]:
            self.rels[k]["pages"].append(pid)
        for p, v in props.items():
            if v:
                self.rels[k][p] = v


# list field -> (relationship type, statement label)
FACT_FIELDS = {
    "diagnostic_criteria": ("HAS_DIAGNOSTIC_CRITERION", "DiagnosticCriterion"),
    "severity_classification": ("HAS_SEVERITY_GRADE", "SeverityGrade"),
    "management_steps": ("HAS_MANAGEMENT_STEP", "ManagementStep"),
    "non_drug_management": ("HAS_INTERVENTION", "Intervention"),
    "red_flags": ("HAS_RED_FLAG", "RedFlag"),
    "referral_criteria": ("HAS_REFERRAL_CRITERION", "ReferralCriterion"),
    "follow_up": ("HAS_FOLLOW_UP", "FollowUp"),
    "prevention": ("HAS_PREVENTION", "Prevention"),
    "dos_and_donts": ("HAS_ADVICE", "Advice"),
}
# list field -> (relationship type, shared entity label)
ENTITY_FIELDS = {
    "symptoms": ("HAS_SYMPTOM", "Symptom"),
    "clinical_signs": ("HAS_SIGN", "ClinicalSign"),
    "risk_factors": ("HAS_RISK_FACTOR", "RiskFactor"),
    "complications": ("HAS_COMPLICATION", "Complication"),
}


def treatment_text(cond: str, t: dict) -> str:
    bits = [t.get("drug") or "", t.get("dose") or "", t.get("route") or "", t.get("frequency") or ""]
    s = " ".join(b for b in bits if b).strip()
    if t.get("duration"):
        s += f" for {t['duration']}"
    ctx = [x for x in (t.get("line_of_therapy"), t.get("indication"), t.get("patient_group")) if x]
    s = f"{cond}: {s}" + (f" ({'; '.join(ctx)})" if ctx else "")
    if t.get("notes"):
        s += f". Note: {t['notes']}"
    return s


def chunks(text: str) -> list[str]:
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + CHUNK_SIZE])
        if i + CHUNK_SIZE >= len(text):
            break
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return out


def main() -> None:
    manifest = {m["url"]: m for m in json.loads(MANIFEST.read_text(encoding="utf-8"))}
    pages = {p["page_id"]: p for p in read_jsonl(PAGES_FILE)}
    extractions = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXTRACT_DIR.glob("*.json"))]
    # keep only current pages (after de-duplication) that contain clinical guidance;
    # cover pages, committee lists, indexes and reference lists are left out of the graph
    extractions = [e for e in extractions if e["page_id"] in pages and e["conditions"]]
    pages = {pid: p for pid, p in pages.items() if pid in {e["page_id"] for e in extractions}}
    print(f"{len(pages)} pages with clinical content")

    # ---- pass 1: collect name variants for fuzzy resolution
    variants: dict[str, Counter] = defaultdict(Counter)
    display: dict[tuple, Counter] = defaultdict(Counter)

    def see(label, raw, keyfn=key_of):
        k = keyfn(raw)
        if k:
            variants[label][k] += 1
            display[(label, k)][clean(raw)] += 1

    for ex in extractions:
        for c in ex["conditions"]:
            see("Condition", c["name"])
            for d in c.get("differential_diagnoses", []):
                see("Condition", d)
            for f, (_, lab) in ENTITY_FIELDS.items():
                for x in c.get(f, []):
                    see(lab, x)
            for inv in c.get("investigations", []):
                see("Investigation", inv["name"])
            for t in c.get("treatments", []):
                if t.get("drug"):
                    see("Drug", t["drug"], drug_key)
    canon = {lab: resolve(cnt) for lab, cnt in variants.items()}

    def ent(g: Graph, label: str, raw: str, keyfn=key_of) -> str | None:
        k = keyfn(raw)
        if not k:
            return None
        ck = canon[label].get(k, k)
        name = display[(label, ck)].most_common(1)[0][0] if display[(label, ck)] else clean(raw)
        if label == "Drug":
            name = name[:1].upper() + name[1:]
        return g.node(f"{label}:{ck}", label, name=name, key=ck)

    g = Graph()

    # ---- pass 2: document structure
    for pid, p in pages.items():
        m = manifest.get(p["source_url"], {})
        spec = clean(p["specialty"]) or "General"
        sid = g.node(f"Specialty:{key_of(spec)}", "Specialty", name=spec)
        gid = g.node(f"Guideline:{hid(p['source_url'])}", "Guideline", title=clean(p["doc_title"]),
                     url=p["source_url"], is_combined=bool(m.get("is_combined")), publisher="ICMR",
                     doc_type=p.get("doc_type", "STW"))
        g.rel(gid, "IN_SPECIALTY", sid)
        page_node = g.node(f"Page:{pid}", "Page", page_id=pid, page_no=p["page_no"],
                           title=clean(p["doc_title"]), url=f"{p['source_url']}#page={p['page_no']}")
        g.rel(page_node, "PAGE_OF", gid)
        for i, ch in enumerate(chunks(p["text"])):
            cid = g.node(f"Chunk:{pid}:{i}", "Chunk", text=ch, page_id=pid, seq=i)
            g.rel(cid, "CHUNK_OF", page_node)

    # ---- pass 3: clinical knowledge
    for ex in extractions:
        pid = ex["page_id"]
        page_node = f"Page:{pid}"
        if page_node not in g.nodes:
            continue
        for c in ex["conditions"]:
            cid = ent(g, "Condition", c["name"])
            if not cid:
                continue
            cnode = g.nodes[cid]
            cname = cnode["name"]
            if c.get("definition") and "definition" not in cnode:
                cnode["definition"] = clean(c["definition"])
            syn = set(cnode.get("synonyms", [])) | {clean(s) for s in c.get("synonyms", []) if clean(s)}
            if syn:
                cnode["synonyms"] = sorted(syn)
            g.rel(cid, "DESCRIBED_IN", page_node, page_id=pid)
            if c.get("icd10"):
                code = clean(c["icd10"]).upper().replace("ICD-10-", "").replace("ICD-10", "").strip(" :-")
                if code:
                    g.rel(cid, "HAS_ICD10", g.node(f"ICD10:{code}", "ICD10", code=code), page_id=pid)
            for grp in c.get("patient_groups", []):
                if (gname := patient_group(grp)):
                    g.rel(cid, "AFFECTS_GROUP", g.node(f"PatientGroup:{gname.lower()}", "PatientGroup", name=gname), page_id=pid)
            for f, (rtype, lab) in ENTITY_FIELDS.items():
                for x in c.get(f, []):
                    if (eid := ent(g, lab, x)):
                        g.rel(cid, rtype, eid, page_id=pid)
            for inv in c.get("investigations", []):
                if (eid := ent(g, "Investigation", inv["name"])):
                    g.rel(cid, "REQUIRES_INVESTIGATION", eid, page_id=pid, purpose=clean(inv.get("purpose", "")))
            for d in c.get("differential_diagnoses", []):
                if (did := ent(g, "Condition", d)) and did != cid:
                    g.rel(cid, "DIFFERENTIAL_DIAGNOSIS", did, page_id=pid)

            for t in c.get("treatments", []):
                text = treatment_text(cname, t)
                if not t.get("drug"):
                    fid = g.node(f"Intervention:{hid(cid, pid, text)}", "Intervention", text=text, page_id=pid, condition=cname)
                    g.rel(cid, "HAS_INTERVENTION", fid)
                    g.rel(fid, "SOURCE", page_node)
                    continue
                tid = g.node(f"Treatment:{hid(cid, pid, text)}", "Treatment", text=text, page_id=pid, condition=cname,
                             **{k: clean(t.get(k, "")) for k in ("dose", "route", "frequency", "duration",
                                                                 "line_of_therapy", "indication", "notes",
                                                                 "patient_group")})
                g.rel(cid, "HAS_TREATMENT", tid)
                g.rel(tid, "SOURCE", page_node)
                if (did := ent(g, "Drug", t["drug"], drug_key)):
                    g.rel(tid, "USES_DRUG", did)
                    g.rel(cid, "TREATED_WITH", did, page_id=pid)
                if (gname := patient_group(t.get("patient_group", ""))):
                    g.rel(tid, "FOR_GROUP", g.node(f"PatientGroup:{gname.lower()}", "PatientGroup", name=gname))

            for f, (rtype, lab) in FACT_FIELDS.items():
                for x in c.get(f, []):
                    x = clean(x)
                    if not x:
                        continue
                    text = f"{cname} - {x}"
                    fid = g.node(f"{lab}:{hid(cid, pid, x)}", lab, text=text, statement=x, page_id=pid, condition=cname)
                    g.rel(cid, rtype, fid)
                    g.rel(fid, "SOURCE", page_node)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    with (GRAPH_DIR / "nodes.jsonl").open("w", encoding="utf-8") as f:
        for n in g.nodes.values():
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    with (GRAPH_DIR / "rels.jsonl").open("w", encoding="utf-8") as f:
        for r in g.rels.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_label = Counter(n["label"] for n in g.nodes.values())
    by_type = Counter(r["type"] for r in g.rels.values())
    print(f"NODES: {len(g.nodes):,}")
    for k, v in by_label.most_common():
        print(f"  {k:22s} {v:,}")
    print(f"RELATIONSHIPS: {len(g.rels):,}")
    for k, v in by_type.most_common():
        print(f"  {k:26s} {v:,}")


if __name__ == "__main__":
    main()
