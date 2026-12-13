# ICMR Clinical Q&A: Knowledge-Graph RAG over Standard Treatment Workflows and Clinical Guidelines

A question-answering pipeline that answers clinical questions **only** from official
**Indian Council of Medical Research (ICMR)** documents: the **Standard Treatment Workflows (STWs)**
and ICMR **clinical guidelines**. The documents are turned into a **Neo4j knowledge graph of
17,012 nodes and 31,541 relationships**. Every answer cites the exact guideline and page it came from.

| | |
|---|---|
| Source corpus | **192 ICMR STW PDFs** (27 specialties, Volumes I–IV) and **8 ICMR clinical guidelines**, giving **482 unique pages with clinical content** |
| Knowledge graph | **17,012 nodes**, **31,541 relationships**, 23 node types, in Neo4j AuraDB |
| Node honesty | Exact and near-duplicate pages removed; cover pages, committee lists and references excluded; spelling variants merged |
| Retrieval | Hybrid GraphRAG: vector search and full-text entity linking, fused with Reciprocal Rank Fusion (RRF), then graph expansion |
| Generation | Gemini, restricted to the retrieved facts, with mandatory `[S#]` page citations |
| Evaluation | **80 held-out questions**: correct guideline at rank 1 **90.0%**, in the top 3 **100.0%**, answers fully correct **88.7%** |

---

## 1. Architecture

```mermaid
flowchart LR
    A[icmr.gov.in<br/>STW page and<br/>guidelines page] -->|download.py| B[202 PDFs]
    B -->|parse.py<br/>text, exact and<br/>near-duplicate removal| C[unique pages]
    C -->|extract.py<br/>Gemini: text + page image<br/>→ Pydantic JSON schema| D[structured facts<br/>per page]
    D -->|build_graph.py<br/>normalisation and<br/>entity resolution| E[nodes / rels]
    E -->|load_neo4j.py<br/>local BGE embeddings| F[(Neo4j<br/>knowledge graph)]
    Q[Clinical question] --> R[qa.py<br/>hybrid retriever]
    F --> R
    R -->|facts + provenance| G[Gemini answer<br/>with citations]
    G --> U[Streamlit UI<br/>app.py]
```

| Stage | File | What it does |
|---|---|---|
| 1. Acquire | `src/download.py` | Scrapes the official ICMR STW page and downloads every STW PDF, recording title, specialty, volume and URL. Also downloads a curated list of ICMR **clinical** guidelines from the guidelines page. Ethics, lab SOPs, surveillance reports and superseded editions are excluded on purpose. News and notice links are filtered out. |
| 2. Parse | `src/parse.py` | Extracts page text with PyMuPDF. **De-duplication:** exact duplicates are removed by content hash. Near-duplicates are removed by word 3-gram overlap of at least 60%, because the complete-manual volumes re-typeset the individual STW pages. Each page is attributed to its most specific document. |
| 3. Extract | `src/extract.py` | An LLM reads each page's **text and a rendered image**. STWs are flowcharts, and the image keeps which box leads to which. It returns JSON following a strict Pydantic schema: conditions, ICD-10, symptoms, signs, risk factors, differentials, diagnostic criteria, severity grades, investigations, drug regimens (drug, dose, route, frequency, duration, line of therapy, indication, patient group), non-drug management, red flags, referral criteria, follow-up and discharge, prevention, and dos and don'ts. The prompt forbids outside knowledge. Bibliography pages are skipped without an LLM call. Results are cached per page and the run can resume. |
| 4. Build | `src/build_graph.py` | Builds the property graph from **pages with clinical content only**. Entity resolution uses a normalised matching key (British and American spellings, word order, plurals, bracketed acronyms) plus fuzzy clustering. *Amoxycillin* and *Amoxicillin* merge, while *Prednisolone* and *Prednisone*, or *Type 1* and *Type 2* diabetes, never do. Every fact keeps its source page. |
| 5. Load | `src/load_neo4j.py` | Embeds conditions, facts and text chunks locally with `BAAI/bge-base-en-v1.5`. Loads them into Neo4j with uniqueness constraints, 3 vector indexes and 2 full-text indexes. |
| 6. Answer | `src/qa.py` | Hybrid GraphRAG retrieval and a grounded, cited answer (section 3). |
| 7. Evaluate | `src/evaluate.py` | Generates held-out questions with a known gold guideline. Measures retrieval accuracy and answer correctness for **every** question. |
| UI | `app.py` | Streamlit app: answer, sources (each link opens the ICMR PDF at the cited page), matched conditions, an interactive subgraph and live graph statistics. |

## 2. Knowledge-graph schema

```mermaid
graph LR
    S[Specialty] --- G[Guideline]
    G --- P[Page]
    P --- CH[Chunk]
    C[Condition] -->|DESCRIBED_IN| P
    C -->|HAS_ICD10| I10[ICD10]
    C -->|HAS_SYMPTOM| SY[Symptom]
    C -->|HAS_SIGN| SG[ClinicalSign]
    C -->|HAS_RISK_FACTOR| RF[RiskFactor]
    C -->|REQUIRES_INVESTIGATION| IN[Investigation]
    C -->|DIFFERENTIAL_DIAGNOSIS| C2[Condition]
    C -->|HAS_COMPLICATION| CO[Complication]
    C -->|AFFECTS_GROUP| PG[PatientGroup]
    C -->|HAS_TREATMENT| T[Treatment]
    T -->|USES_DRUG| D[Drug]
    T -->|FOR_GROUP| PG
    C -->|HAS_RED_FLAG / HAS_REFERRAL_CRITERION /<br/>HAS_MANAGEMENT_STEP / HAS_DIAGNOSTIC_CRITERION /<br/>HAS_SEVERITY_GRADE / HAS_INTERVENTION /<br/>HAS_FOLLOW_UP / HAS_PREVENTION / HAS_ADVICE| F[Fact nodes]
    T -->|SOURCE| P
    F -->|SOURCE| P
```

* **Shared entities** (Condition, Drug, Symptom, Investigation, and so on) are merged across every document.
  That makes cross-guideline questions possible, such as finding every condition treated with a given drug.
* **Guideline statements** (Treatment, RedFlag, ReferralCriterion, and so on; 8,290 nodes with the extra label `:Fact`)
  each have a `SOURCE` edge to their page. Shared-entity relationships carry the list of `pages` they came from.
  **Every fact can be traced to its guideline and page.**
* `PatientGroup` uses a controlled vocabulary of 12 populations. Free-text population wording stays on the treatment node.

Node counts in the loaded graph:

| Label | Nodes |
|---|---:|
| Treatment | 2,701 |
| Chunk | 2,278 |
| Intervention | 1,545 |
| ManagementStep | 1,244 |
| Investigation | 1,134 |
| ClinicalSign | 1,047 |
| Symptom | 807 |
| RiskFactor | 790 |
| Condition | 747 |
| RedFlag | 698 |
| Drug | 551 |
| Complication | 508 |
| Page | 482 |
| ReferralCriterion | 480 |
| DiagnosticCriterion | 464 |
| Advice | 409 |
| FollowUp | 359 |
| SeverityGrade | 261 |
| Guideline | 169 |
| ICD10 | 164 |
| Prevention | 129 |
| Specialty | 33 |
| PatientGroup | 12 |
| **Total** | **17,012** |

Check it yourself in Neo4j Browser: `MATCH (n) RETURN count(n)`. Example queries are in [`docs/cypher_examples.md`](docs/cypher_examples.md).

## 3. How a question is answered

1. **Candidate conditions** come from four signals, combined with Reciprocal Rank Fusion:
   * vector search over condition embeddings (name, synonyms, definition)
   * Lucene full-text search over entity names and synonyms, with fuzzy matching for misspellings
   * vector search over guideline statements (`:Fact`), each mapped to its condition
   * vector search over raw page chunks, each mapped to the conditions on that page
2. **Graph expansion.** For the top 3 conditions, every connected fact is collected with its provenance:
   treatments with doses, red flags, referral criteria, investigations and so on. Facts from the
   best-matching guideline pages are ranked first.
3. **Grounded generation.** The LLM receives only the retrieved facts and excerpts, each tagged `[S#]` with a
   guideline and page. It must cite them, quote doses exactly, and say when the guidelines do not cover the question
   rather than guess. **There are no hard-coded answers.** Every answer is generated from what was retrieved.
4. **Resilience.** Gemini free-tier quotas are per model, so `config.generate` falls back to the next model on a
   rate limit, marks a model as exhausted when it reaches its daily quota, and uses explicit request timeouts.

## 4. Evaluation (every question tested)

`python src/evaluate.py make` samples guideline pages. For each one, an LLM writes a realistic clinician question,
without naming the document, plus 2–4 reference key points from that page. Each question therefore has a known
**gold guideline**. `python src/evaluate.py run` answers **every** question with the full pipeline, then scores it:

* **Guideline Hit@1 / Hit@3:** the gold guideline is the top-ranked, or among the top 3, retrieved documents. This measures retrieval only.
* **Cites gold:** the generated answer cites the gold guideline.
* **Answer score:** an LLM judge compares the answer with the reference key points. 2 means correct and complete, 1 partial, 0 wrong.

| Metric | All (80) | STW questions (60) | Clinical-guideline questions (20) |
|---|---:|---:|---:|
| **Correct guideline ranked 1st (Hit@1)** | **90.0%** | 90.0% | 90.0% |
| **Correct guideline in top 3 (Hit@3)** | **100.0%** | 100.0% | 100.0% |
| Answer cites the gold guideline | 96.3% | | |
| **Answer fully correct (score 2)** | **88.7%** | 90.0% | 85.0% |
| Answer at least partially correct (score ≥ 1) | 97.5% | | |
| Mean answer score (0–2) | 1.863 | | |

All 80 questions were answered and graded. Answers were generated and judged with `gemini-3.1-flash-lite`,
the model with free-tier quota left on the evaluation day. In the app, `gemini-2.5-flash` is the first choice.
Hit@1 is strict: a miss is counted even when the top document is a different ICMR guideline on the same topic
(for example, a tuberculous-meningitis question from the Index-TB guideline that retrieved the TB-meningitis STW first).

Per-question results, including retrieved guidelines, matched conditions, the answer and the judge's reason, are in
[`eval/results.json`](eval/results.json). The questions are in [`eval/questions.json`](eval/questions.json).

## 5. Setup and run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # then fill in GEMINI_API_KEY and the Neo4j AuraDB credentials
```

Rebuild everything from scratch:

```bash
cd src
python download.py          # STW + clinical guideline PDFs -> data/raw/
python parse.py             # unique pages -> data/pages.jsonl
python extract.py           # LLM extraction -> data/extracted/*.json (cached, resumable)
python build_graph.py       # -> data/graph/nodes.jsonl, rels.jsonl
python load_neo4j.py --reset
```

The extracted JSON in `data/extracted/` is committed to the repository, so you can skip the LLM step: run
`download.py`, `parse.py`, `build_graph.py` and `load_neo4j.py`.

Ask questions:

```bash
python src/qa.py "When should a child with severe pneumonia be referred?"
streamlit run app.py
```

## 6. Design decisions

* **Why a knowledge graph instead of plain vector RAG?** STWs are dense flowcharts. Chunking them scrambles which
  dose belongs to which severity or patient group. Typed facts keep that structure: a `Treatment` node holds the
  drug, dose, route, frequency, duration, indication and patient group together. Retrieval can then return *all*
  red flags or *all* referral criteria for a condition, not only whichever chunk happens to be most similar.
* **Page image plus text for extraction.** A flowchart PDF's text layer has no reading order. The rendered page lets
  the model follow the arrows between boxes. STWs were extracted with `gemini-2.5-flash`, because tests showed
  lighter models lose flowchart structure. Narrative clinical-guideline pages were extracted with
  `gemini-3.5-flash-lite`, which matched `gemini-2.5-flash` on those pages in side-by-side tests.
* **Honest node count.** Near-duplicate removal and a "clinical pages only" rule mean the 17,012 nodes are
  distinct pieces of guideline knowledge, not repeated pages or front matter.
* **Provenance first.** Every fact carries its page, so every answer sentence can be cited and checked against
  the original PDF. This matters for clinical safety.
* **Hybrid retrieval.** Vector search handles paraphrases ("heart attack" for STEMI). Full-text search handles exact
  drug and disease names and abbreviations. RRF combines the two without score tuning.
* **Local embeddings.** BGE-base runs on CPU through ONNX: no API rate limits for about 11k texts, and no external
  call when a question is asked.

## 7. Limitations and next steps

* Extraction is done by an LLM. Rare mistakes are possible, which is why answers cite pages and the UI links the PDF.
* Two downloaded clinical guidelines (INOSA sleep apnea, Type 1 diabetes) and the remaining pages of the Index-TB
  guideline were not extracted within the Gemini free-tier daily quota. Re-running `python src/extract.py` after the
  quota resets adds them. Pages are cached, so only the missing ones are processed.
* Coverage is limited to ICMR STWs and the included guidelines. Questions outside them are declined.
* Not a medical device. It is intended for decision support and education only.

## Data sources

* Indian Council of Medical Research, *Standard Treatment Workflows of India*, Volumes I–IV:
  <https://www.icmr.gov.in/standard-treatment-workflows-stws>
* ICMR guidelines: <https://www.icmr.gov.in/guidelines>
