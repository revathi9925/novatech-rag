import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag import viz
from rag.evaluation import run_eval
from rag.ingest import chunk_pages, extract_pages
from rag.llm import generate_answer
from rag.retrieval import (DEFAULT_SEM_THRESHOLD, DEFAULT_TFIDF_THRESHOLD, METHODS,
                           Retriever, is_sufficient)
from rag.store import VectorStore

load_dotenv()
st.set_page_config(page_title="NovaTech RAG", page_icon="📚", layout="wide")


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore(os.getenv("CHROMA_PATH", "chroma_db"))


@st.cache_resource
def get_retriever() -> Retriever:
    return Retriever(get_store())


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def index_files(named_bytes, chunk_size, overlap):
    total = 0
    for name, data in named_bytes:
        pages = extract_pages(data, name)
        total += store.add_chunks(chunk_pages(pages, chunk_size, min(overlap, chunk_size - 1)))
    return total


store, retriever = get_store(), get_retriever()

st.title("📚 NovaTech RAG")
st.caption("Upload PDFs → grounded answers with page citations → compare retrieval methods → evaluate.")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, 50)
    overlap = st.slider("Chunk overlap (characters)", 0, 500, 150, 10)
    if st.button("Index uploaded files", disabled=not files):
        n = index_files([(f.name, f.getvalue()) for f in files], chunk_size, overlap)
        st.success(f"Indexed {n} chunks.")
    sample = Path("_data")
    if sample.exists() and any(sample.iterdir()) and st.button("Index _data/ folder"):
        n = index_files([(p.name, p.read_bytes()) for p in sample.iterdir()
                         if p.suffix.lower() in {".pdf", ".txt"}], chunk_size, overlap)
        st.success(f"Indexed {n} chunks.")
    docs = store.list_docs()
    if docs:
        st.subheader("Indexed")
        for name, n in docs.items():
            c1, c2 = st.columns([4, 1])
            c1.write(f"{name} ({n} chunks)")
            if c2.button("🗑", key=f"del_{name}"):
                store.delete_doc(name)
                st.rerun()
    st.header("Retrieval")
    method = st.selectbox("Method", METHODS)
    k = st.slider("Top-k chunks", 1, 8, 4)
    sem_thr = st.slider("Min semantic similarity", 0.0, 0.8, DEFAULT_SEM_THRESHOLD, 0.01)
    tfidf_thr = st.slider("Min TF-IDF score", 0.0, 0.5, DEFAULT_TFIDF_THRESHOLD, 0.01)

question = st.text_input("Ask a question about your documents")
tab_ask, tab_cmp, tab_eval, tab_corpus = st.tabs(
    ["💬 Ask", "⚖️ Compare methods", "📊 Evaluation", "🗺️ Corpus"])

with tab_ask:
    if not question:
        st.info("Type a question above.")
    elif store.count() == 0:
        st.warning("Index some documents first (sidebar).")
    else:
        hits = retriever.search(question, method, k)
        if not is_sufficient(hits, sem_thr, tfidf_thr):
            st.info("I don't have enough evidence in the indexed documents to answer that.")
        else:
            key = get_api_key()
            if not key:
                st.error("Set GROQ_API_KEY (env var, .env or Streamlit secrets).")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        st.markdown(generate_answer(question, hits, api_key=key))
                    except Exception as e:  # network / quota / model errors
                        st.error(f"LLM call failed: {e}")
        fig = viz.score_bars(hits)
        if fig:
            st.plotly_chart(fig, width="stretch")
        with st.expander(f"Retrieved evidence ({len(hits)} chunks)", expanded=True):
            for i, h in enumerate(hits, 1):
                sem = f"semantic {h['sem']:.2f}" if h.get("sem") is not None else ""
                tf = f"tfidf {h['tfidf']:.2f}" if h.get("tfidf") is not None else ""
                st.markdown(f"**[{i}] {h['source']} — page {h['page']}**  \n`{sem} {tf}`")
                st.write(h["text"])
                st.divider()

with tab_cmp:
    if not question or store.count() == 0:
        st.info("Index documents and enter a question to compare semantic, TF-IDF and hybrid retrieval.")
    else:
        results = {m: retriever.search(question, m, k) for m in METHODS}
        fig, overlap = viz.method_comparison(results)
        if fig:
            st.plotly_chart(fig, width="stretch")
        st.caption("Jaccard overlap between the chunk sets each method retrieved (1.0 = identical).")
        st.dataframe(overlap)
        cols = st.columns(len(METHODS))
        for c, m in zip(cols, METHODS):
            c.metric(f"{m}: evidence sufficient?", "yes" if is_sufficient(results[m], sem_thr, tfidf_thr) else "no")

with tab_eval:
    st.write("Runs your question set against the indexed documents (retrieval + refusal metrics, no LLM calls).")
    qa_file = st.file_uploader("Q&A set (JSON) — default: eval/qa_set.json", type=["json"], key="qa")
    if st.button("Run evaluation", disabled=store.count() == 0):
        try:
            qa = json.loads(qa_file.getvalue()) if qa_file else json.loads(Path("eval/qa_set.json").read_text())
        except Exception as e:
            st.error(f"Could not read Q&A set: {e}")
            st.stop()
        rows = run_eval(retriever, qa, k, sem_thr, tfidf_thr)
        st.session_state["eval_rows"], st.session_state["eval_qa"] = rows, qa
    if "eval_rows" in st.session_state:
        rows, qa = st.session_state["eval_rows"], st.session_state["eval_qa"]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.plotly_chart(viz.eval_chart(rows), width="stretch")
        hm = viz.question_doc_heatmap(store, [q["question"] for q in qa])
        if hm:
            st.plotly_chart(hm, width="stretch")
        st.caption("Full answer-quality scoring (keyword recall, faithfulness) runs via `python evaluate.py --answers`.")

with tab_corpus:
    if store.count() == 0:
        st.info("Index documents to see corpus statistics.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Documents", len(store.list_docs()))
        c2.metric("Chunks", store.count())
        c3.metric("Chunk size / overlap", f"{chunk_size} / {overlap}")
        per_doc, hist, pca = viz.corpus_figures(store)
        st.plotly_chart(per_doc, width="stretch")
        st.plotly_chart(hist, width="stretch")
        if pca:
            st.plotly_chart(pca, width="stretch")
