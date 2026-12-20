"""RAG explorer: run retrieval yourself and watch every step — embedding, vector search,
BM25, fusion, threshold — plus a 2-D map of the knowledge base and a strategy comparison."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from advisor import knowledge, session
from advisor.chat_render import MODE_NAMES, render_rag_trace
from advisor.config import settings
from advisor.personas import PERSONAS
from advisor.ui import SERIES_COLORS, inject_css

session.require_user()
inject_css("#7C3AED")
st.markdown("""<div class="hero"><h1>🔬 RAG explorer</h1>
<p>See exactly how retrieval works: type a question, pick a strategy, and inspect every step and score.</p>
<div class="pipeline"><span>1 Embed</span><span>2 Vector search</span><span>3 BM25 keywords</span>
<span>4 Rank / fuse (RRF)</span><span>5 Threshold + top-k</span><span>6 Context to the LLM</span></div></div>""",
            unsafe_allow_html=True)

c1, c2 = st.columns([1, 2])
pid = c1.selectbox("Knowledge base", list(PERSONAS), format_func=lambda p: f"{PERSONAS[p].icon} {PERSONAS[p].name}")
collection = PERSONAS[pid].collection
query = c2.text_input("Question", value=PERSONAS[pid].starters[0][:120])
s1, s2, s3, s4 = st.columns(4)
mode = s1.selectbox("Strategy", list(knowledge.RETRIEVAL_MODES), index=list(knowledge.RETRIEVAL_MODES).index("hybrid"),
                    format_func=lambda m: MODE_NAMES[m], help="\n".join(f"{k}: {v}" for k, v in knowledge.RETRIEVAL_MODES.items()))
k = s2.slider("Top-k", 1, 12, settings.retrieval_k)
threshold = s3.slider("Min relevance", 0.0, 0.9, settings.min_relevance, 0.05)
alpha = s4.slider("Hybrid α (vector weight)", 0.0, 1.0, settings.hybrid_alpha, 0.05, disabled=mode != "hybrid")

tab_steps, tab_map, tab_compare = st.tabs(["🪜 Step by step", "🗺️ Knowledge-base map", "⚖️ Compare strategies"])

if not query.strip():
    st.stop()
try:
    result = knowledge.search_with_trace(collection, query, k=k, mode=mode, min_relevance=threshold, alpha=alpha)
except Exception as exc:
    st.error(f"Retrieval failed: {exc}")
    st.stop()

with tab_steps:
    render_rag_trace(result.trace, "explorer")
    st.markdown("**Passages that would be sent to the model**")
    for i, (doc, score) in enumerate(result.hits, 1):
        with st.expander(f"[{i}] {doc.metadata.get('source')} · relevance {score:.2f}"):
            st.write(doc.page_content)
    if not result.hits:
        st.warning("Nothing passes the filter — lower the threshold, increase k, or try the keyword/hybrid strategy.")

with tab_map:
    st.caption("Every chunk is a point; nearby points have similar meaning (embeddings projected to 2-D with PCA). "
               "The star is your question; ringed points were selected.")
    vs = knowledge.get_vectorstore(collection)
    data = vs._collection.get(include=["embeddings", "metadatas", "documents"], limit=1500)
    if not data["ids"]:
        st.info("This knowledge base is empty.")
    else:
        embs = np.asarray(data["embeddings"], dtype=float)
        q = np.asarray(knowledge.get_embeddings().embed_query(query), dtype=float)
        allm = np.vstack([embs, q])
        centred = allm - allm.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        xy = centred @ vt[:2].T
        selected = {doc.id for doc, _ in result.hits}
        df = pd.DataFrame({"x": xy[:-1, 0], "y": xy[:-1, 1],
                           "source": [(m or {}).get("source", "?")[:40] for m in data["metadatas"]],
                           "snippet": [d[:140] for d in data["documents"]],
                           "selected": [i in selected for i in data["ids"]]})
        sources = list(dict.fromkeys(df["source"]))[:8]
        df["src"] = df["source"].where(df["source"].isin(sources), "other")
        domain = sources + (["other"] if (df["src"] == "other").any() else [])
        pts = alt.Chart(df).mark_circle(size=55, opacity=0.65).encode(
            x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None),
            color=alt.Color("src:N", scale=alt.Scale(domain=domain, range=(SERIES_COLORS + ["#94A3B8"])[:len(domain)]),
                            legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=260)),
            tooltip=["source:N", "snippet:N"])
        ring = alt.Chart(df[df["selected"]]).mark_circle(size=230, fillOpacity=0, stroke="#0F172A",
                                                          strokeWidth=2).encode(x="x:Q", y="y:Q")
        star = alt.Chart(pd.DataFrame({"x": [xy[-1, 0]], "y": [xy[-1, 1]], "label": ["your question"]})).mark_point(
            shape="diamond", size=320, filled=True, color="#DC2626").encode(x="x:Q", y="y:Q", tooltip=["label:N"])
        st.altair_chart((pts + ring + star).properties(height=460).configure_view(strokeWidth=0),
                        use_container_width=True)
        st.caption(f"{len(df):,} chunks shown. 2-D projections distort distances — use the scores, not the map, for decisions.")

with tab_compare:
    st.caption("The same question through every strategy. Overlap shows how differently they choose context.")
    picks, rows = {}, []
    for m in knowledge.RETRIEVAL_MODES:
        r = knowledge.search_with_trace(collection, query, k=k, mode=m, min_relevance=threshold, alpha=alpha)
        picks[m] = [d.id for d, _ in r.hits]
        rows.append({"strategy": MODE_NAMES[m], "passages": len(r.hits),
                     "avg relevance": round(float(np.mean([s for _, s in r.hits])), 3) if r.hits else 0.0,
                     "time (ms)": r.trace["timings_ms"]["total"],
                     "sources": ", ".join(sorted({d.metadata.get("source", "?")[:30] for d, _ in r.hits}))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    names = list(knowledge.RETRIEVAL_MODES)
    overlap = [{"a": MODE_NAMES[a].split(" (")[0], "b": MODE_NAMES[b].split(" (")[0],
                "jaccard": (len(set(picks[a]) & set(picks[b])) / len(set(picks[a]) | set(picks[b])))
                if (picks[a] or picks[b]) else 1.0} for a in names for b in names]
    hm = alt.Chart(pd.DataFrame(overlap)).mark_rect(cornerRadius=3).encode(
        x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None),
        color=alt.Color("jaccard:Q", scale=alt.Scale(domain=[0, 1], range=["#f1f5f9", "#2a78d6"]),
                        legend=alt.Legend(title="overlap")),
        tooltip=["a:N", "b:N", alt.Tooltip("jaccard:Q", format=".2f")])
    txt = alt.Chart(pd.DataFrame(overlap)).mark_text().encode(x="a:N", y="b:N", text=alt.Text("jaccard:Q", format=".2f"))
    st.markdown("**Overlap of selected passages (Jaccard, 1 = identical)**")
    st.altair_chart((hm + txt).properties(height=230).configure_view(strokeWidth=0), use_container_width=True)
