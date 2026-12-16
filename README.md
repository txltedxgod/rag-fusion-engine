# RAG Fusion Engine

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/rag-fusion-engine/actions)

A Retrieval-Augmented Generation (RAG) search service in Python combining feature-hashed dense retrieval, Okapi BM25+ lexical scoring, multi-query expansion, Reciprocal Rank Fusion (RRF), and cross-encoder span reranking over FastAPI.

![RAG Fusion Engine Demo](assets/demo.gif)

## Architecture

- **Multi-query expansion (`rag_fusion/fusion.py`)**: Generates complementary query perspectives from the user prompt.
- **Hybrid store (`src/services/fusion.py`, `rag_fusion/store.py`)**: Pairs dense vector similarity with Okapi BM25+ lexical scoring and metadata filtering.
- **Reciprocal Rank Fusion**: Combines ranked lists using `RRF(d) = sum(1 / (k + rank(d)))` (`k = 60`).
- **FastAPI service (`src/main.py`, `src/api/v1/router.py`)**: REST endpoints for document CRUD and hybrid search.

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart_rrf.py
```

Or run the API server:

```bash
uvicorn src.main:app --reload
```

## Tests

```bash
pytest
```

## License

[MIT](LICENSE)
