# Hybrid retrieval

The company chat endpoint uses normalized Hugging Face embeddings with Qdrant
dense search, local BM25 keyword search, reciprocal-rank fusion, context-aware
query expansion through the configured LLM provider, and a local Hugging Face
cross-encoder reranker. The cross-encoder is applied after candidate retrieval;
exact keyword matches remain eligible as a fallback. Multi-condition questions
are also searched as independent clauses. Short scalar arrays in structured
JSON are indexed together with their field label and parent identity, while
longer and nested records retain structure-aware chunking. Results preserve
source and section metadata.

Uploaded files remain scoped to `/ask-document`.

Inspect the selected chunks and component scores locally with:

```powershell
## Stop the backend first; local Qdrant permits only one process per path.
C:\ProgramData\miniconda3\python.exe scripts\debug_retrieval.py "Where are CloudNexus offices located?"
```

The debug output includes the query variants, dense and BM25 scores/ranks, RRF
score, reranker score/rank, source, section, and retrieved text. It uses the
same production retriever and does not change the chat API response. Restart
the backend after the debug run.

The company index is versioned as `cloudnexus_company_data_v3`. Rebuild it
after changing the ingestion, chunking, or retrieval-index format. Stop the
backend first when it uses the local `qdrant_db` directory, then run from the
project root:

```powershell
C:\ProgramData\miniconda3\python.exe scripts\create_vector_db.py
```

Set `QDRANT_PATH` before running the command to build at another location.
Restart the backend after the build.

Retrieval settings can be overridden with environment variables:

| Variable | Default | Purpose |
| --- | ---: | --- |
| `RAG_TOP_K` | `10` | Maximum chunks passed to answer generation |
| `RAG_ENUMERATIVE_TOP_K` | `12` | Maximum chunks for list/all/every-style questions |
| `RAG_FETCH_K` | `30` | Candidates fetched from each search |
| `RAG_RRF_K` | `60` | Reciprocal-rank-fusion constant |
| `RAG_FEEDBACK_DOCUMENTS` | `4` | Dense results used for optional local feedback |
| `RAG_FEEDBACK_WEIGHT` | `0.0` | Optional feedback-vector blend; disabled by default to avoid reinforcing off-topic first-pass results |
| `RAG_MIN_DENSE_SCORE` | `0.48` | Minimum cosine score counted as dense evidence |
| `RAG_MIN_KEYWORD_SCORE` | `0.05` | Minimum BM25 score |
| `RAG_MIN_KEYWORD_COVERAGE` | `0.5` | Minimum IDF-weighted query-token coverage |
| `RAG_MIN_EXACT_KEYWORD_COVERAGE` | `0.9` | High-coverage exact-match fallback when reranking |
| `RAG_MIN_RELEVANCE_SCORE` | `0.0` | Minimum final relevance score |
| `RAG_QUERY_EXPANSION_ENABLED` | `true` | Enable provider-generated, context-aware alternate search queries |
| `RAG_MAX_QUERY_EXPANSIONS` | `2` | Maximum alternate queries per request |
| `RAG_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Hugging Face cross-encoder model; set empty to disable |
| `RAG_RERANK_CANDIDATES` | `30` | Fused candidates scored by the cross-encoder |
| `RAG_MIN_RERANKER_SCORE` | `-1.0` | Minimum cross-encoder score for a candidate |

Run the corpus-backed retrieval checks with:

```powershell
C:\ProgramData\miniconda3\python.exe -m unittest scripts.test_hybrid_retriever
```

The test suite builds an isolated temporary Qdrant collection from the actual
corpus, uses the local cross-encoder, and does not modify the production index.
It covers company profile, locations, employees, roles/departments, skills and
projects, technical job descriptions, policies, holidays, work shifts, and
multi-section questions.
