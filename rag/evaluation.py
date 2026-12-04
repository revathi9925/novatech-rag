"""Retrieval / refusal / (optional) answer-quality evaluation shared by CLI and app."""
from __future__ import annotations

from rag.retrieval import (DEFAULT_SEM_THRESHOLD, DEFAULT_TFIDF_THRESHOLD, METHODS,
                           is_sufficient)


def run_eval(retriever, qa: list[dict], k: int = 4,
             sem_thr: float = DEFAULT_SEM_THRESHOLD,
             tfidf_thr: float = DEFAULT_TFIDF_THRESHOLD,
             generate: bool = False) -> list[dict]:
    """Return one metrics row per retrieval method."""
    answerable = [q for q in qa if q.get("answerable")]
    unanswerable = [q for q in qa if not q.get("answerable")]
    rows = []
    for m in METHODS:
        hit, rr, answered = 0, 0.0, 0
        kw_hit, kw_rr, kw_n = 0, 0.0, 0
        kw_scores, faithful = [], []
        for q in answerable:
            hits = retriever.search(q["question"], m, k)
            srcs = [h["source"] for h in hits]
            if q.get("expected_source") in srcs:
                hit += 1
                rr += 1.0 / (srcs.index(q["expected_source"]) + 1)
            kws = [w.lower() for w in q.get("expected_keywords", [])]
            if kws:  # chunk-level check: does a retrieved chunk contain all expected keywords?
                kw_n += 1
                for rank, h in enumerate(hits, 1):
                    if all(w in h["text"].lower() for w in kws):
                        kw_hit += 1
                        kw_rr += 1.0 / rank
                        break
            if is_sufficient(hits, sem_thr, tfidf_thr):
                answered += 1
                if generate:
                    from rag.llm import build_context, generate_answer

                    ans = generate_answer(q["question"], hits)
                    kws = q.get("expected_keywords", [])
                    if kws:
                        kw_scores.append(sum(w.lower() in ans.lower() for w in kws) / len(kws))
                    verdict = generate_answer(
                        f"Context:\n{build_context(hits)}\n\nAnswer:\n{ans}\n\n"
                        "Is every claim in the answer supported by the context? "
                        "Reply only YES or NO.", [])
                    faithful.append(verdict.strip().upper().startswith("YES"))
        refused = sum(not is_sufficient(retriever.search(q["question"], m, k), sem_thr, tfidf_thr)
                      for q in unanswerable)
        n, u = max(len(answerable), 1), max(len(unanswerable), 1)
        row = {"method": m, "hit@k": hit / n, "MRR": rr / n,
               "kw_hit@k": kw_hit / max(kw_n, 1), "kw_MRR": kw_rr / max(kw_n, 1),
               "answered": answered / n, "refusal_ok": refused / u}
        if generate:
            row["keyword_recall"] = sum(kw_scores) / max(len(kw_scores), 1)
            row["faithfulness"] = sum(faithful) / max(len(faithful), 1)
        rows.append(row)
    return rows
