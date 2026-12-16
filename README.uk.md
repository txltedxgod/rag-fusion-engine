# RAG Fusion Engine

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/rag-fusion-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/rag-fusion-engine/actions)

Пошуковий RAG-сервіс на Python, що поєднує векторний пошук із feature hashing, лексичне ранжування Okapi BM25+, розширення запиту, Reciprocal Rank Fusion (RRF) та переранжування поверх FastAPI.

![Демо RAG Fusion Engine](assets/demo.gif)

## Архітектура

- **Розширення запиту (`rag_fusion/fusion.py`)**: Формує кілька додаткових формулювань початкового запиту.
- **Гібридне сховище (`src/services/fusion.py`, `rag_fusion/store.py`)**: Поєднує косинусну близькість векторів, Okapi BM25+ та фільтрацію метаданих.
- **Reciprocal Rank Fusion**: Об'єднує списки результатів за формулою `RRF(d) = sum(1 / (k + rank(d)))` (`k = 60`).
- **FastAPI-сервіс (`src/main.py`, `src/api/v1/router.py`)**: REST-ендпоїнти для керування документами й гібридного пошуку.

## Швидкий запуск

```bash
pip install -r requirements.txt
python examples/quickstart_rrf.py
```

Або запуск API-сервера:

```bash
uvicorn src.main:app --reload
```

## Тести

```bash
pytest
```

## Ліцензія

[MIT](LICENSE)
