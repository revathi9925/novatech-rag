# NovaTech RAG 

![CI](https://github.com/<your-username>/<your-repo>/actions/workflows/ci.yml/badge.svg)

A document question-answering system. Upload PDFs/TXT files, ask questions, and get answers that are
**grounded in your documents and cite file + page**. If the documents don't contain enough evidence,
the system refuses instead of guessing.

## How it works
```mermaid
flowchart LR
  A[PDF / TXT upload] --> B[PyMuPDF text extraction]
  B --> C[Page-aware chunking + overlap]
  C --> D[(ChromaDB persistent store<br/>cosine embeddings)]
  Q[Question] --> E{Retriever}
  D --> E
  E -->|semantic| F[Evidence gate]
  E -->|TF-IDF| F
  E -->|hybrid: reciprocal rank fusion| F
  F -->|enough evidence| G[Groq LLM, context only]
  F -->|too weak| H[Refuse]
  G --> I[Answer with file + page citations]
```

## Features
- PDF/TXT ingestion with configurable chunk size and overlap; every chunk keeps its page number
- Persistent ChromaDB index; re-uploading a file does not create duplicates
- Three retrieval methods that can be compared side by side: semantic, TF-IDF, hybrid (RRF)
- Evidence threshold: weak retrieval → "not enough information" instead of a hallucinated answer
- Streamlit app with four tabs: Ask, Compare methods, Evaluation, Corpus (Plotly charts)
- FastAPI backend (`/ingest`, `/query`, `/documents`, `/health`) with automatic docs at `/docs`
- Evaluation script: hit@k, MRR, answered rate, refusal rate, keyword recall, LLM-judged faithfulness
- 16 automated tests (pytest) run by GitHub Actions on every push; Docker image included

## Run locally
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env      # then add your own GROQ_API_KEY
streamlit run app.py        # UI  -> http://localhost:8501
uvicorn api:app --reload    # API -> http://localhost:8000/docs
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
Tests use a small deterministic embedder so they run offline; the real app uses ChromaDB's default
embedding model.

## Evaluation
Put your documents in `_data/`, write your questions in `eval/qa_set.json`
(include questions the documents cannot answer), then:
```bash
python evaluate.py --docs _data --answers
```
Results are saved to `eval/results.json`.

### Results
| Method | hit@k | MRR | Answered | Refusal rate |
|---|---|---|---|---|
| semantic | _fill from results.json_ | | | |
| tfidf | | | | |
| hybrid | | | | |

_Test set: N questions over M documents (describe your documents here)._

## Docker
```bash
docker build -t novatech-rag .
docker run -p 8501:8501 -e GROQ_API_KEY=... -v novatech_data:/data novatech-rag          # UI
docker run -p 8000:8000 -e GROQ_API_KEY=... -v novatech_data:/data novatech-rag \
  uvicorn api:app --host 0.0.0.0 --port 8000                                              # API
```

## Limitations
- Thresholds (semantic 0.25, TF-IDF 0.08) were chosen on a small test set and should be re-tuned per corpus.
- Scanned PDFs without a text layer are not supported (no OCR).
- The default embedding model is general-purpose English.
- The faithfulness score uses an LLM judge, which is itself imperfect.

## Security
API keys come from environment variables, `.env` or Streamlit secrets (all git-ignored). Never commit keys.
