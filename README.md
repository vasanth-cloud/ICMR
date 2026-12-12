# ICMR Clinical Q&A — Knowledge-Graph RAG over Standard Treatment Workflows

> **Status: work in progress.** Clinical-guideline extraction is still running (it is limited by the Gemini free-tier daily quota). The final graph will have more than 14,000 nodes. Final numbers and evaluation results will be added on completion.

A question-answering pipeline that answers clinical questions **only** from the official
**Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs)**. The
workflows are turned into a **Neo4j knowledge graph of 11,044 nodes and 18,658 relationships**.
Every answer cites the exact guideline and page it came from.

| | |
|---|---|
| Source corpus | 192 STW + 10 clinical-guideline official ICMR STW PDFs across 28+ specialties (Volumes I–IV), 200 clinical unique pages |
| Knowledge graph | **11,044 nodes**, **18,658 relationships**, 21 node types (Neo4j AuraDB) |
| Retrieval | Hybrid GraphRAG: vector + full-text entity linking, fused with RRF, then graph expansion |
| Generation | Gemini 2.5 Flash, constrained to retrieved facts, with mandatory `[S#]` page citations |
| Evaluation | 60+ held-out questions: guideline **Hit@1 (pending)**, **Hit@3 (pending)**, answers fully correct **(pending)** |

---

## 1. Architecture

```mermaid
flowchart LR
    A[icmr.gov.in<br/>STW page] -->|download.py| B[193 STW PDFs]
    B -->|parse.py<br/>page text + de-dup| C[unique pages]
    C -->|extract.py<br/>Gemini: text + page image<br/>→ JSON schema| D[structured facts<br/>per page]
    D -->|build_graph.py<br/>normalise + fuzzy<br/>entity resolution| E[nodes / rels]
    E -->|load_neo4j.py<br/>BGE embeddings| F[(Neo4j<br/>knowledge graph)]
    Q[Clinical question] --> R[qa.py retriever]
    F --> R
    R -->|facts + provenance| G[Gemini answer<br/>with citations]
    G --> U[Streamlit UI app.py]
```

### Pipeline stages

| Stage | File | What it does |
|---|---|---|
| 1. Acquire | `src/download.py` | Scrapes the official ICMR STW page and downloads every STW PDF, recording title, specialty, volume and URL. News and notice links on the same page are filtered out. |
| 2. Parse | `src/parse.py` | Extracts page text with PyMuPDF. Pages repeated in the "(All)" and volume PDFs are dropped using a content hash, so every fact is counted once and attributed to the most specific document. |
| 3. Extract | `src/extract.py` | Gemini 2.5 Flash reads each page's **text and rendered image**. STWs are flowcharts, and the image keeps which box leads to which. It returns JSON following a strict Pydantic schema: conditions, ICD-10, symptoms, signs, risk factors, differentials, diagnostic criteria, severity grades, investigations, drug regimens (drug, dose, route, frequency, duration, line of therapy, indication, patient group), non-drug management, red flags, referral criteria, follow-up and discharge, prevention, and dos and don'ts. The prompt forbids outside knowledge. Results are cached per page. |
| 4. Build | `src/build_graph.py` | Normalises names and resolves entities (fuzzy clustering, so *Paracetamol* and *paracetomol* become one node, while *type 1* and *type 2* never merge). Builds the property graph with page-level provenance on every fact. |
| 5. Load | `src/load_neo4j.py` | Embeds conditions, facts and text chunks locally with `BAAI/bge-base-en-v1.5`, loads them into Neo4j, and creates uniqueness constraints, 3 vector indexes and 2 full-text indexes. |
| 6. Answer | `src/qa.py` | Hybrid GraphRAG retrieval and a grounded, cited answer (details below). |
| 7. Evaluate | `src/evaluate.py` | Generates a held-out question set and measures guideline retrieval accuracy and answer correctness. |
| UI | `app.py` | Streamlit app: answer, linked sources (opens the PDF at the cited page), matched conditions, an interactive subgraph and live graph statistics. |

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

* **Shared entities** (Condition, Drug, Symptom, Investigation, and so on) are merged across all
  guidelines. That lets the graph answer cross-guideline questions, for example which conditions
  use a given drug.
* **Guideline statements** (Treatment, RedFlag, ReferralCriterion, and so on) are separate nodes. Each one
  has a `SOURCE` edge to its page, and shared-entity relationships carry the `pages` they came
  from, so **every fact is traceable to its guideline and page**.

Node counts in the loaded graph:

_Final counts will be added when the build completes._

## 3. How a question is answered

1. **Candidate conditions** are found by four signals and combined with Reciprocal Rank Fusion:
   * vector search over condition embeddings (name, synonyms, definition)
   * Lucene full-text search over entity names and synonyms, with fuzzy matching for misspellings
   * vector search over guideline statements (`:Fact`), mapped to their condition
   * vector search over raw page chunks, mapped to the conditions on that page
2. **Graph expansion**: for the top 3 conditions, every connected fact (treatments with doses, red
   flags, referral criteria, investigations, and so on) is collected with its provenance. Facts from the
   best-matching guideline pages are ranked first.
3. **Grounded generation**: Gemini receives only the retrieved facts and excerpts, each tagged `[S#]`
   with a guideline and page. It must cite them, quote doses exactly, and say when the STWs do not
   cover the question rather than guess.

## 4. Evaluation

`src/evaluate.py make` samples 60+ guidelines. For each one, Gemini reads one page and writes a realistic
clinician question, without mentioning the document, plus 2–4 reference key points. Each
question therefore has a known gold guideline. `src/evaluate.py run` then answers every
question with the full pipeline.

| Metric | Score |
|---|---|
| _pending final run_ | |

Per-question results, including retrieved guidelines and the judge's reasons, are in `eval/results.json`.

## 5. Setup and run

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env    # then fill in GEMINI_API_KEY and the Neo4j credentials
```

Rebuild everything from scratch:

```bash
cd src
python download.py          # ~250 MB of PDFs -> data/raw/stw
python parse.py             # -> data/pages.jsonl
python extract.py           # Gemini extraction -> data/extracted/*.json (cached, resumable)
python build_graph.py       # -> data/graph/nodes.jsonl, rels.jsonl
python load_neo4j.py --reset
```

The extracted JSON (`data/extracted/`) is committed to the repository, so you can skip the
Gemini extraction step and run only `parse.py`, `build_graph.py` and `load_neo4j.py`.

Ask questions:

```bash
python src/qa.py "When should a child with severe pneumonia be referred?"
streamlit run app.py
```

## 6. Design decisions

* **Why a knowledge graph instead of plain vector RAG?** STWs are dense flowcharts. Chunking them
  scrambles which dose belongs to which severity or patient group. Extracting typed facts keeps
  that structure: a `Treatment` node holds the drug, dose, route, frequency, duration, indication and
  patient group together. Retrieval can then pull *all* red flags or *all* referral criteria for a
  condition, not only whichever chunk happens to be most similar.
* **Page image plus text for extraction.** The text layer of a flowchart PDF has no reading order. The
  rendered page lets the model see the arrows between boxes.
* **Provenance first.** Every fact carries its page, so every answer sentence can be cited and
  checked against the original PDF. This matters for clinical safety.
* **Hybrid retrieval.** Vector search handles paraphrases ("heart attack" for STEMI). Full-text search
  handles exact drug and disease names and abbreviations. RRF combines the two without score tuning.
* **Local embeddings.** BGE-base runs on CPU through ONNX, so there are no API rate limits for about 20k texts
  and no external call when a question is asked.

## 7. Limitations

* Extraction is done by an LLM. Rare mistakes are possible, which is why answers cite pages and the UI links the PDF.
* Coverage is limited to ICMR STWs. Questions outside them are explicitly declined.
* Not a medical device. It is intended for decision support and education only.

## Data source

Indian Council of Medical Research, *Standard Treatment Workflows of India*, Volumes I–IV:
<https://www.icmr.gov.in/standard-treatment-workflows-stws>
