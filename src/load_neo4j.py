"""Step 5: embed text-bearing nodes and load the graph into Neo4j (Aura).

  python load_neo4j.py --reset     # wipe the database first, then load
Creates uniqueness constraints, vector indexes (Chunk, Fact, Condition) and
full-text indexes used by the Q&A retriever.
"""
import argparse
import json
from collections import defaultdict

from config import DATA, EMBED_DIM, neo4j_database, neo4j_driver, read_jsonl
from embed import embed_documents

GRAPH_DIR = DATA / "graph"
FACT_LABELS = {"Treatment", "Intervention", "DiagnosticCriterion", "SeverityGrade", "ManagementStep",
               "RedFlag", "ReferralCriterion", "FollowUp", "Prevention", "Advice"}
ENTITY_LABELS = ["Condition", "Drug", "Symptom", "ClinicalSign", "Investigation", "RiskFactor", "Complication"]
BATCH = 500


def condition_text(n: dict) -> str:
    parts = [n["name"]]
    if n.get("synonyms"):
        parts.append("also called " + ", ".join(n["synonyms"]))
    if n.get("definition"):
        parts.append(n["definition"])
    return ". ".join(parts)


def run_batches(session, query: str, rows: list[dict], **params) -> None:
    for i in range(0, len(rows), BATCH):
        session.run(query, rows=rows[i:i + BATCH], **params).consume()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    nodes = read_jsonl(GRAPH_DIR / "nodes.jsonl")
    rels = read_jsonl(GRAPH_DIR / "rels.jsonl")

    # ---- embeddings
    targets = [n for n in nodes if n["label"] == "Chunk" or n["label"] in FACT_LABELS or n["label"] == "Condition"]
    texts = [condition_text(n) if n["label"] == "Condition" else n["text"] for n in targets]
    vecs = embed_documents(texts)
    for n, v in zip(targets, vecs):
        n["embedding"] = v.tolist()

    driver = neo4j_driver()
    with driver.session(database=neo4j_database()) as s:
        if args.reset:
            print("wiping database ...")
            s.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS").consume()

        labels = sorted({n["label"] for n in nodes})
        for lab in labels:
            s.run(f"CREATE CONSTRAINT {lab.lower()}_id IF NOT EXISTS FOR (n:{lab}) REQUIRE n.id IS UNIQUE").consume()

        by_label = defaultdict(list)
        for n in nodes:
            props = {k: v for k, v in n.items() if k not in ("label",)}
            by_label[n["label"]].append({"id": n["id"], "props": props})
        for lab, rows in by_label.items():
            extra = ":Fact" if lab in FACT_LABELS else ""
            run_batches(s, f"UNWIND $rows AS r MERGE (n:{lab} {{id: r.id}}) SET n += r.props, n{extra or ':' + lab}", rows)
            print(f"  loaded {len(rows):>6,} {lab}")

        groups = defaultdict(list)
        for r in rels:
            sl, dl = r["src"].split(":", 1)[0], r["dst"].split(":", 1)[0]
            props = {k: v for k, v in r.items() if k not in ("src", "dst", "type")}
            groups[(sl, r["type"], dl)].append({"src": r["src"], "dst": r["dst"], "props": props})
        for (sl, typ, dl), rows in groups.items():
            run_batches(s, f"UNWIND $rows AS r MATCH (a:{sl} {{id: r.src}}) MATCH (b:{dl} {{id: r.dst}}) "
                           f"MERGE (a)-[x:{typ}]->(b) SET x += r.props", rows)
        print(f"  loaded {len(rels):,} relationships")

        for name, lab in [("chunk_embedding", "Chunk"), ("fact_embedding", "Fact"), ("condition_embedding", "Condition")]:
            s.run(f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{lab}) ON n.embedding "
                  f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}").consume()
        s.run("CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:" + "|".join(ENTITY_LABELS) +
              ") ON EACH [n.name, n.synonyms]").consume()
        s.run("CREATE FULLTEXT INDEX fact_text IF NOT EXISTS FOR (n:Fact|Chunk) ON EACH [n.text]").consume()
        s.run("CALL db.awaitIndexes(600)").consume()

        total_n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        total_r = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"DATABASE NOW HOLDS {total_n:,} nodes and {total_r:,} relationships")
    driver.close()


if __name__ == "__main__":
    main()
