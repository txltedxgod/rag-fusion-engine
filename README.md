# RAG Fusion Engine

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

A hybrid search engine in **Python** and **FastAPI** that combines dense vector similarity, Okapi BM25+ lexical scoring, multi-query expansion, Reciprocal Rank Fusion (`RRF`), and optional cross-encoder reranking.

## Highlights

- **Hybrid retrieval** — combines feature-hashed dense embeddings with Okapi BM25+ term scoring (`src/services/fusion.py`, `rag_fusion/store.py`).
- **Multi-query RRF** — generates query variants and fuses ranked lists via `RRF(d) = sum(1 / (k + rank(d)))` (`k = 60`).
- **Metadata filtering & reranking** — filters candidates by metadata attributes and optionally reranks top results.
- **REST API & library** — exposes FastAPI endpoints under `/api/v1` alongside importable Python modules (`rag_fusion/`).

---

## Architecture

```mermaid
flowchart LR
    Q[Query] --> EXP[Multi-Query Expansion]
    EXP --> DENSE[Dense Vector Search]
    EXP --> BM25[Okapi BM25+]
    DENSE --> RRF[Reciprocal Rank Fusion k=60]
    BM25 --> RRF
    RRF --> RERANK[Cross-Encoder Reranker]
```

## Project layout

```text
src/
  main.py            # FastAPI application entrypoint
  api/v1/router.py   # /api/v1/documents and /api/v1/search routes
  core/              # Config and custom exceptions
  schemas/           # Pydantic request/response models
  services/fusion.py # DenseVectorStore and ReciprocalRankFusionEngine
rag_fusion/          # Standalone library package (fusion, pipeline, store, api)
examples/            # quickstart_rrf.py
tests/               # pytest suite (test_fusion.py, test_benchmarks.py)
```

## Quick start

```bash
pip install -r requirements.txt
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## API

```bash
# Index a document
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d '{"text": "Reciprocal Rank Fusion combines multiple retrieval rankings.", "metadata": {"topic": "ir"}}'

# Hybrid search
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "rank fusion retrieval", "top_k": 5, "num_queries": 3, "rerank": true}'
```

## Testing

```bash
pytest -v tests/
```

## License

[MIT](LICENSE)
