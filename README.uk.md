# RAG Fusion Engine

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

Гібридний пошуковий рушій на **Python** та **FastAPI**, що поєднує косинусну близькість векторів, лексичне ранжування Okapi BM25+, розширення запиту, Reciprocal Rank Fusion (`RRF`) і переранжування результатів.

## Ключові особливості

- **Гібридний пошук** — поєднує векторні ембединги на основі feature hashing із лексичним скорингом Okapi BM25+ (`src/services/fusion.py`, `rag_fusion/store.py`).
- **Мультизапитний RRF** — формує варіанти запиту та об’єднує рейтинги за формулою `RRF(d) = sum(1 / (k + rank(d)))` (`k = 60`).
- **Фільтрація та переранжування** — підтримує фільтри за метаданими й опційне переранжування топ-кандидатів.
- **REST API і бібліотека** — надає ендпоїнти `/api/v1` на FastAPI та імпортований пакет `rag_fusion/`.

---

## Архітектура

```mermaid
flowchart LR
    Q[Запит] --> EXP[Розширення запиту]
    EXP --> DENSE[Векторний пошук]
    EXP --> BM25[Okapi BM25+]
    DENSE --> RRF[Reciprocal Rank Fusion k=60]
    BM25 --> RRF
    RRF --> RERANK[Переранжування]
```

## Структура проєкту

```text
src/
  main.py            # Точка входу FastAPI
  api/v1/router.py   # Маршрути /api/v1/documents та /api/v1/search
  core/              # Конфігурація та винятки
  schemas/           # Pydantic-схеми запитів і відповідей
  services/fusion.py # DenseVectorStore та ReciprocalRankFusionEngine
rag_fusion/          # Окремий пакет бібліотеки (fusion, pipeline, store, api)
examples/            # quickstart_rrf.py
tests/               # Тести pytest (test_fusion.py, test_benchmarks.py)
```

## Швидкий старт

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
# Індексація документа
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d '{"text": "Reciprocal Rank Fusion combines multiple retrieval rankings.", "metadata": {"topic": "ir"}}'

# Гібридний пошук
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "rank fusion retrieval", "top_k": 5, "num_queries": 3, "rerank": true}'
```

## Тестування

```bash
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
