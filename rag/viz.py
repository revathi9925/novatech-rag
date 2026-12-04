"""Plotly figures for the Streamlit app."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _label(i: int, h: dict) -> str:
    return f"[{i}] {h['source']} p{h['page']}"


def score_bars(hits: list[dict]):
    rows = []
    for i, h in enumerate(hits, 1):
        if h.get("sem") is not None:
            rows.append({"chunk": _label(i, h), "score": h["sem"], "type": "semantic (cosine)"})
        if h.get("tfidf") is not None:
            rows.append({"chunk": _label(i, h), "score": h["tfidf"], "type": "TF-IDF cosine"})
    if not rows:
        return None
    fig = px.bar(pd.DataFrame(rows), x="chunk", y="score", color="type", barmode="group",
                 title="Retrieval scores per chunk")
    fig.update_layout(xaxis_title=None, yaxis_title="score", legend_title=None)
    return fig


def method_comparison(results: dict[str, list[dict]]):
    """Heatmap of which chunks each method retrieved (cell text = rank) + overlap table."""
    chunk_ids, labels = [], {}
    for hits in results.values():
        for h in hits:
            if h["id"] not in labels:
                chunk_ids.append(h["id"])
                labels[h["id"]] = f"{h['source']} p{h['page']} · {h['text'][:25]}…"
    methods = list(results)
    z, text = [], []
    for cid in chunk_ids:
        zr, tr = [], []
        for m in methods:
            ids = [h["id"] for h in results[m]]
            if cid in ids:
                zr.append(1); tr.append(f"#{ids.index(cid) + 1}")
            else:
                zr.append(0); tr.append("")
        z.append(zr); text.append(tr)
    fig = None
    if chunk_ids:
        fig = go.Figure(go.Heatmap(z=z, x=methods, y=[labels[c] for c in chunk_ids], text=text,
                                   texttemplate="%{text}", colorscale=[[0, "#eeeeee"], [1, "#3b82f6"]],
                                   showscale=False))
        fig.update_layout(title="Which chunks each method retrieved (cell = rank)",
                          yaxis_autorange="reversed", height=max(250, 40 * len(chunk_ids) + 120))
    sets = {m: {h["id"] for h in results[m]} for m in methods}
    overlap = pd.DataFrame(
        [[len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for b in methods] for a in methods],
        index=methods, columns=methods).round(2)
    return fig, overlap


def eval_chart(rows: list[dict]):
    df = pd.DataFrame(rows)
    metrics = [c for c in ["hit@k", "MRR", "kw_hit@k", "kw_MRR", "answered", "refusal_ok", "keyword_recall", "faithfulness"]
               if c in df.columns]
    long = df.melt(id_vars="method", value_vars=metrics, var_name="metric", value_name="value")
    fig = px.bar(long, x="metric", y="value", color="method", barmode="group",
                 range_y=[0, 1.05], title="Evaluation by retrieval method")
    fig.update_layout(xaxis_title=None, yaxis_title="score (0–1)", legend_title=None)
    return fig


def question_doc_heatmap(store, questions: list[str], n: int = 20):
    """Best semantic similarity of each question to each document."""
    sources = sorted(store.list_docs())
    if not sources or not questions:
        return None
    mat = np.zeros((len(questions), len(sources)))
    for i, q in enumerate(questions):
        for h in store.query(q, n):
            j = sources.index(h["source"])
            mat[i, j] = max(mat[i, j], h["sem"])
    fig = px.imshow(mat, x=sources, y=[q[:55] for q in questions], text_auto=".2f", aspect="auto",
                    color_continuous_scale="Blues", title="Question × document semantic similarity")
    fig.update_layout(height=max(300, 32 * len(questions) + 150))
    return fig


def corpus_figures(store):
    chunks, emb = store.embeddings_matrix()
    if not chunks:
        return None, None, None
    df = pd.DataFrame(chunks)
    df["length"] = df["text"].str.len()
    per_doc = px.bar(df.groupby("source").size().reset_index(name="chunks"), x="source", y="chunks",
                     title="Chunks per document")
    hist = px.histogram(df, x="length", color="source", nbins=30, title="Chunk length distribution (characters)")
    pca = None
    if len(chunks) >= 3 and emb.shape[0] == len(chunks):
        from sklearn.decomposition import PCA

        xy = PCA(n_components=2).fit_transform(emb)
        df["x"], df["y"] = xy[:, 0], xy[:, 1]
        df["preview"] = df["text"].str[:80]
        pca = px.scatter(df, x="x", y="y", color="source", hover_data=["page", "preview"],
                         title="Chunk embedding map (PCA, 2D)")
    return per_doc, hist, pca
