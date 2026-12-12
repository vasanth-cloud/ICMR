"""Streamlit UI for the ICMR STW Knowledge-Graph Q&A.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).parent / "src"))
from qa import answer, q  # noqa: E402

st.set_page_config(page_title="ICMR STW Clinical Q&A", page_icon="🩺", layout="wide")

EXAMPLES = [
    "What is the fluid management for compensated shock in a child with dengue?",
    "When should a patient with acute kidney injury be referred?",
    "What is the first-line treatment for scabies?",
    "What investigations are needed for suspected abdominal tuberculosis?",
    "Red flag signs in a child with severe pneumonia?",
    "How is postpartum haemorrhage managed?",
]


@st.cache_data(ttl=60)
def graph_stats():
    labels = q("MATCH (n) UNWIND labels(n) AS l WITH l WHERE l <> 'Fact' RETURN l AS label, count(*) AS n ORDER BY n DESC")
    total_n = q("MATCH (n) RETURN count(n) AS c")[0]["c"]
    total_r = q("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
    guides = q("MATCH (g:Guideline) RETURN count(g) AS c")[0]["c"]
    return total_n, total_r, guides, labels


def subgraph_html(R) -> str:
    from pyvis.network import Network

    net = Network(height="520px", width="100%", directed=True, bgcolor="#ffffff")
    net.barnes_hut(gravity=-6000, spring_length=140)
    colors = {"Condition": "#d62728", "Drug treatment": "#1f77b4", "Red flag": "#ff7f0e", "Referral criterion": "#9467bd",
              "Investigation": "#2ca02c", "Symptom": "#8c564b", "Guideline": "#7f7f7f"}
    for c in R.conditions:
        net.add_node(c["id"], label=c["name"], color=colors["Condition"], size=28, shape="dot")
    shown = 0
    for f in R.facts:
        if shown >= 60:
            break
        nid = f"{f['cid']}|{f['kind']}|{f['text'][:60]}"
        label = f["text"].split(" - ", 1)[-1][:45]
        net.add_node(nid, label=label, title=f"{f['kind']}: {f['text']}", color=colors.get(f["kind"], "#17becf"), size=12)
        net.add_edge(f["cid"], nid, title=f["kind"])
        shown += 1
    for pid in R.page_rank[:4]:
        p = R.pages[pid]
        gid = f"G|{pid}"
        net.add_node(gid, label=f"{p['title'][:35]} p{p['page_no']}", color=colors["Guideline"], shape="box")
        for c in R.conditions:
            if any(f["page_id"] == pid and f["cid"] == c["id"] for f in R.facts):
                net.add_edge(c["id"], gid, title="DESCRIBED_IN")
    return net.generate_html()


# ---------------------------------------------------------------- layout
st.title("🩺 ICMR Standard Treatment Workflow — Knowledge Graph Q&A")
st.caption("Answers are generated only from facts retrieved from a Neo4j knowledge graph built from official ICMR STWs, "
           "with page-level citations. For decision support only — always verify with the source document.")

with st.sidebar:
    st.header("Knowledge graph")
    if st.button("↻ Refresh stats"):
        graph_stats.clear()
    try:
        n, r, g, labels = graph_stats()
        c1, c2 = st.columns(2)
        c1.metric("Nodes", f"{n:,}")
        c2.metric("Relationships", f"{r:,}")
        st.metric("ICMR guideline documents", g)
        with st.expander("Nodes by label"):
            st.dataframe(labels, hide_index=True, use_container_width=True)
    except Exception as e:  # pragma: no cover
        st.error(f"Neo4j not reachable: {e}")
    st.header("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex

question = st.text_input("Ask a clinical question", key="question",
                         placeholder="e.g. What is the first-line treatment for hypertension in adults?")

if question:
    with st.spinner("Retrieving from the knowledge graph and generating a grounded answer..."):
        try:
            out = answer(question)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                st.warning("All Gemini models are rate-limited right now (free tier). Please retry in about a minute.")
            else:
                st.error(f"Something went wrong: {str(e)[:300]}")
            st.stop()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Answer")
        st.markdown(out["answer"])
    with right:
        st.subheader("Guidelines used")
        for s in out["sources"]:
            st.markdown(f"**[{s['tag']}]** [{s['title']}]({s['url']}) — page {s['page_no']}  \n"
                        f"<small>{s['specialty']}</small>", unsafe_allow_html=True)
        st.subheader("Matched conditions")
        for c in out["conditions"]:
            st.write(f"• {c['name']}  (fusion score {c['score']})")
    R = out["retrieval"]
    with st.expander("Retrieved knowledge-graph subgraph", expanded=True):
        components.html(subgraph_html(R), height=540, scrolling=False)
    with st.expander(f"Retrieved facts ({len(R.facts)})"):
        st.dataframe([{"condition": f["condition"], "type": f["kind"], "fact": f["text"],
                       "source": f"{R.pages.get(f['page_id'], {}).get('title', '')} p{R.pages.get(f['page_id'], {}).get('page_no', '')}"}
                      for f in R.facts], hide_index=True, use_container_width=True)
