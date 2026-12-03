"""CLI evaluation.  python evaluate.py --docs _data --qa eval/qa_set.json [--answers] [--k 4]
Writes eval/results.json so you can quote real numbers on your resume."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from rag.evaluation import run_eval
from rag.ingest import chunk_pages, extract_pages
from rag.retrieval import Retriever
from rag.store import VectorStore

load_dotenv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="_data")
    ap.add_argument("--qa", default="eval/qa_set.json")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--answers", action="store_true",
                    help="also score generated answers (uses Groq)")
    a = ap.parse_args()

    shutil.rmtree("eval_db", ignore_errors=True)
    store = VectorStore("eval_db", "eval")
    for p in Path(a.docs).iterdir():
        if p.suffix.lower() in {".pdf", ".txt"}:
            store.add_chunks(chunk_pages(extract_pages(p.read_bytes(), p.name)))
    qa = json.loads(Path(a.qa).read_text())
    rows = run_eval(Retriever(store), qa, a.k, generate=a.answers)
    print(f"{store.count()} chunks | {len(qa)} questions | k={a.k}\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    Path("eval/results.json").write_text(json.dumps(
        {"k": a.k, "n_questions": len(qa), "n_chunks": store.count(), "results": rows}, indent=2))
    print("\nSaved eval/results.json")


if __name__ == "__main__":
    main()
