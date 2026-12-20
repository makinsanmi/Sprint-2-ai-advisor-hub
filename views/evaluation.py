"""RAG evaluation dashboard: retrieval metrics (free), LLM-judge and RAGAS (multi-model)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from advisor import evaluation, knowledge
from advisor.config import settings
from advisor.model_picker import api_key_inputs, model_picker, session_api_keys
from advisor.personas import PERSONAS
from advisor.ui import inject_css, metric_bar_chart

inject_css("#2563EB")

st.markdown("""<div class="hero"><h1>📊 RAG Evaluation</h1>
<p>Measure retrieval quality and answer quality on golden Q&A datasets — and compare models side by side.</p>
<div class="pipeline"><span>Retrieval: hit rate · MRR · context precision · key-fact recall</span>
<span>LLM judge: faithfulness · relevancy · correctness</span><span>RAGAS</span></div></div>""",
            unsafe_allow_html=True)

RETRIEVAL_METRICS = {"hit_rate": "Hit rate@k", "mrr": "MRR", "context_precision": "Context precision",
                     "key_fact_recall": "Key-fact recall"}
JUDGE_METRICS = {"faithfulness": "Faithfulness", "answer_relevancy": "Answer relevancy",
                 "answer_correctness": "Answer correctness", "ragas_faithfulness": "RAGAS faithfulness",
                 "ragas_answer_relevancy": "RAGAS relevancy", "ragas_context_precision": "RAGAS ctx precision",
                 "ragas_context_recall": "RAGAS ctx recall", "ragas_factual_correctness": "RAGAS factual corr."}


def to_long(summary: pd.DataFrame, series_col: str, metrics: dict) -> pd.DataFrame:
    cols = [c for c in metrics if c in summary]
    long = summary.melt(id_vars=[series_col], value_vars=cols, var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(metrics)
    return long.dropna(subset=["score"])


def bar(progress_bar):
    return lambda f, m: progress_bar.progress(min(max(f, 0.0), 1.0), text=m)


def ensure_indexed(pids: list[str]) -> None:
    empty = [p for p in pids if knowledge.collection_stats(PERSONAS[p].collection)["chunks"] == 0]
    if empty:
        pb = st.progress(0.0, text="Indexing knowledge bases…")
        for i, p in enumerate(empty):
            pb.progress(i / len(empty), text=f"Indexing {PERSONAS[p].name}…")
            knowledge.ingest_directory(PERSONAS[p].collection, settings.knowledge_base_dir / p)
        pb.empty()


datasets = evaluation.available_datasets()
with st.sidebar:
    st.markdown("#### Evaluation set")
    personas = st.multiselect("Assistants", datasets, default=datasets,
                              format_func=lambda p: f"{PERSONAS[p].icon} {PERSONAS[p].name}")
    n_q = sum(len(evaluation.load_dataset(p)) for p in personas)
    st.caption(f"{n_q} golden questions · files in `eval/datasets/`")
    with st.popover("🔑 API keys for this session"):
        api_key_inputs()

tab_ret, tab_gen, tab_hist = st.tabs(["🔎 Retrieval (free)", "🤖 Generation, judge & RAGAS", "🗂 Past results"])

# --------------------------------------------------------------------------- #
with tab_ret:
    st.caption("No LLM calls: measures whether the vector search brings back the right passages.")
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Top-k", 1, 10, settings.retrieval_k)
    mode_opts = ["similarity", "mmr", "keyword", "hybrid"]
    mode = c2.radio("Search", mode_opts, horizontal=True,
                    index=mode_opts.index(settings.retrieval_mode) if settings.retrieval_mode in mode_opts else 0)
    min_rel = c3.slider("Min relevance", 0.0, 0.9, settings.min_relevance, 0.05,
                        help="Chunks scoring below this cosine relevance are dropped.")
    b1, b2 = st.columns(2)
    run = b1.button("▶ Run retrieval evaluation", type="primary", use_container_width=True, disabled=not personas)
    grid = b2.button("🧪 Compare strategies (k × similarity/MMR/keyword/hybrid) — offline A/B", use_container_width=True, disabled=not personas)
    if run:
        ensure_indexed(personas)
        pb = st.progress(0.0, text="Starting…")
        df = pd.concat([evaluation.evaluate_retrieval(p, k, mode, bar(pb), min_rel) for p in personas],
                       ignore_index=True)
        pb.empty()
        st.session_state["ret_df"] = df
        evaluation.save_results(df, "retrieval", evaluation.summarize(df, ["persona"]))
    if grid:
        ensure_indexed(personas)
        pb = st.progress(0.0, text="Starting…")
        st.session_state["grid_df"] = evaluation.compare_retrieval_configs(
            personas, ks=(3, 5, 8), modes=("similarity", "mmr", "keyword", "hybrid"), progress=bar(pb),
            min_relevance=min_rel)
        pb.empty()

    if "ret_df" in st.session_state:
        df = st.session_state["ret_df"]
        cols = st.columns(4)
        for col, (m, label) in zip(cols, RETRIEVAL_METRICS.items()):
            col.metric(label, f"{df[m].mean():.0%}")
        summ = evaluation.summarize(df, ["persona"])
        summ["persona"] = summ["persona"].map(lambda p: PERSONAS[p].name)
        st.markdown("**By assistant**")
        st.altair_chart(metric_bar_chart(to_long(summ, "persona", RETRIEVAL_METRICS), "metric", "score",
                                         "persona", list(summ["persona"])), use_container_width=True)
        st.dataframe(summ, hide_index=True, use_container_width=True)
        with st.expander("Per-question results (look here for failures)"):
            st.dataframe(df.sort_values("key_fact_recall"), hide_index=True, use_container_width=True)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), "retrieval_eval.csv")

    if "grid_df" in st.session_state:
        g = st.session_state["grid_df"].copy()
        g["config"] = g["retrieval_mode"] + " · k=" + g["k"].astype(str)
        st.markdown("**Configuration comparison** — pick the config with the best recall/precision balance, "
                    "then set `RETRIEVAL_MODE` / `RETRIEVAL_K` in `.env`.")
        st.altair_chart(metric_bar_chart(to_long(g, "config", RETRIEVAL_METRICS), "metric", "score", "config",
                                         list(g["config"])), use_container_width=True)
        st.dataframe(g.drop(columns=["config"]), hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
with tab_gen:
    st.caption("Generates an answer per question with each model (RAG-only, no tools), then a judge model "
               "scores it. Costs API calls: questions × models × ~2 calls (more with RAGAS).")
    n_models = st.number_input("Models to compare", 1, 4, 2)
    defaults = [settings.llm_model, "openai:gpt-4o-mini", "anthropic:claude-sonnet-5-5", "google:gemini-2.5-flash"]
    mcols = st.columns(int(n_models))
    models = []
    for i, col in enumerate(mcols):
        with col:
            models.append(model_picker(f"eval-gen-{i}", defaults[i], label=f"Model {i + 1}"))
    jc1, jc2 = st.columns([2, 1])
    with jc1:
        judge = model_picker("eval-judge", settings.eval_judge_model or settings.llm_model, label="Judge")
    with jc2:
        max_q = st.slider("Questions per assistant", 1, 7, 3)
        use_ragas = st.checkbox("Also compute RAGAS metrics", value=False,
                                help="Industry-standard metrics; several extra judge calls per answer.")
    est = len(personas) * max_q * len(set(models))
    st.info(f"≈ {est} answers · ≈ {est * (2 + (5 if use_ragas else 0))} LLM calls")
    if st.button("▶ Run generation evaluation", type="primary", disabled=not personas):
        ensure_indexed(personas)
        pb = st.progress(0.0, text="Starting…")
        cfg = evaluation.EvalConfig(persona_ids=personas, generator_models=list(dict.fromkeys(models)),
                                    judge_model=judge, use_ragas=use_ragas, max_questions=max_q,
                                    api_keys=session_api_keys())
        try:
            df = evaluation.evaluate_rag(cfg, bar(pb))
            st.session_state["gen_df"] = df
            evaluation.save_results(df.drop(columns=["contexts"], errors="ignore"), "generation",
                                    evaluation.summarize(df, ["model"]))
        except Exception as exc:
            st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")
        pb.empty()

    if "gen_df" in st.session_state:
        df = st.session_state["gen_df"]
        if "error" in df and df["error"].notna().any():
            st.warning(f"{df['error'].notna().sum()} answers failed, e.g.: {df['error'].dropna().iloc[0]}")
        summ = evaluation.summarize(df, ["model"])
        if not summ.empty:
            best = summ.sort_values("answer_correctness", ascending=False).iloc[0] if "answer_correctness" in summ else None
            if best is not None:
                st.success(f"🏆 Highest answer correctness: **{best['model']}** ({best['answer_correctness']:.0%})")
            st.altair_chart(metric_bar_chart(to_long(summ, "model", JUDGE_METRICS), "metric", "score", "model",
                                             list(summ["model"])), use_container_width=True)
            st.dataframe(summ, hide_index=True, use_container_width=True)
        with st.expander("Per-question answers and judge reasoning"):
            show = [c for c in ["model", "persona", "question", "answer", "faithfulness", "answer_relevancy",
                                "answer_correctness", "judge_reasoning", "latency_s", "error"] if c in df]
            st.dataframe(df[show], hide_index=True, use_container_width=True)
        st.download_button("⬇️ Download CSV", df.drop(columns=["contexts"], errors="ignore").to_csv(index=False),
                           "generation_eval.csv")

# --------------------------------------------------------------------------- #
with tab_hist:
    files = sorted(evaluation.RESULTS_DIR.glob("*.csv"), reverse=True) if evaluation.RESULTS_DIR.exists() else []
    if not files:
        st.caption("No saved results yet. Runs are saved to `eval/results/`.")
    else:
        pick = st.selectbox("Saved run", files, format_func=lambda p: p.name)
        st.dataframe(pd.read_csv(pick), hide_index=True, use_container_width=True)
