# NovaTech RAG

![CI](https://github.com/revathi9925/novatech-rag/actions/workflows/ci.yml/badge.svg)

**Live demo:** [https://novatech-rag-vqm48kefwwhzmacjp3esja.streamlit.app/](https://novatech-rag-vqm48kefwwhzmacjp3esja.streamlit.app/)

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

## Screenshots
| Ask | Compare methods |
|---|---|
| ![Ask](docs/ask.png) | ![Compare](docs/compare.png) |

| Evaluation | Corpus |
|---|---|
| ![Evaluation](docs/evaluation.png) | ![Corpus](docs/corpus.png) |

## Features
- PDF/TXT ingestion with configurable chunk size and overlap; every chunk keeps its page number
- Persistent ChromaDB index; re-uploading a file does not create duplicates
- Three retrieval methods that can be compared side by side: semantic, TF-IDF, hybrid (RRF)
- Evidence threshold: weak retrieval → "not enough information" instead of a hallucinated answer
- Streamlit app with four tabs: Ask, Compare methods, Evaluation, Corpus (Plotly charts)
- FastAPI backend (`/ingest`, `/query`, `/documents`, `/health`) with automatic docs at `/docs`
- Evaluation script: hit@k, MRR, keyword hit, answered rate, refusal rate (optional: LLM-judged answer quality)
- 16 automated tests (pytest) run by GitHub Actions on every push
- Docker image for containerized deployment

## Run locally
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env      # then add your own GROQ_API_KEY
streamlit run app.py        # UI  -> http://localhost:8501
uvicorn api:app --reload    # API -> http://localhost:8000/docs
```

## Run with Docker
1. Copy `.env.example` to `.env` and add your own `GROQ_API_KEY`.
2. Build and run the API:
```bash
docker build -t novatech-rag .
docker run -p 8000:8000 --env-file .env novatech-rag
```
3. Open http://localhost:8000/docs

To run the Streamlit UI from the same image instead:
```bash
docker run -p 8501:8501 --env-file .env novatech-rag \
  streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

Note: the index lives inside the container, so upload your documents again after a restart.

### Example query
Question: "What are the password requirements?" (`POST /query`, method `hybrid`, k = 4)

![Query response](docs/query_response.png)

The answer lists the 12-character minimum, the character rules, no reuse of the last 5 passwords and the
90-day change, each with a `[1]` citation. The `sources` list shows the semantic and TF-IDF scores for each chunk.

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
python evaluate.py --docs _data
```
Results are saved to `eval/results.json`. Add `--answers` to also score answer quality with an LLM
(it needs enough Groq tokens per minute, so it can hit the free-tier rate limit).

### Results
| Method | hit@k | MRR | kw_hit@k | kw_MRR | Answered | Refusal OK |
|---|---|---|---|---|---|---|
| semantic | 0.923 | 0.904 | 0.885 | 0.833 | 0.654 | 0.833 |
| tfidf | 1.000 | 1.000 | 0.923 | 0.878 | 0.808 | 0.833 |
| **hybrid** | **1.000** | 0.962 | **0.962** | 0.862 | **0.885** | 0.833 |

- Test set: 32 questions (26 answerable, 6 unanswerable) over 5 documents (49 chunks), top-k = 4.
- Documents: NovaTech security policy, HR policy, engineering standards, onboarding guide, and the CloudDesk Pro product knowledge base.
- hit@k / MRR: was the right file in the top results. kw_hit@k / kw_MRR: does a retrieved chunk contain the expected keywords.
- Answered: share of answerable questions the system answered. Refusal OK: share of unanswerable questions it refused.
- Refusal thresholds (semantic 0.45, TF-IDF 0.15) were tuned on this same question set.
- Hybrid retrieval gives the best balance of retrieval quality and answer rate.

## Limitations
- Thresholds (semantic 0.45, TF-IDF 0.15) were tuned on a small test set and should be re-tuned per corpus.
- Refusal is not perfect: 1 of 6 out-of-scope questions was still answered.
- Scanned PDFs without a text layer are not supported (no OCR).
- The default embedding model is general-purpose English.
- The faithfulness score uses an LLM judge, which is itself imperfect.

## Security
API keys come from environment variables, `.env` or Streamlit secrets (all git-ignored). Never commit keys.