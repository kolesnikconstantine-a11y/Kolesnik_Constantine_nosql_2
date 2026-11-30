import os
import re
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/arxiv_subset.parquet"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

# Три різнопланові запити для порівняння BM25, Vector Search та Hybrid (RRF):
# 1. Запит із точними вузькими термінами (сильна сторона BM25)
# 2. Концептуальний/описовий запит без точних ключових слів (сильна сторона Vector Search)
# 3. Змішаний науковий запит (де RRF поєднує обидва сигнали)
TEST_QUERIES = [
    "Markov Chain Monte Carlo Metropolis-Hastings sampling",
    "methods for teaching computers to understand human language and meaning",
    "Support Vector Machine kernel classification for gene expression",
]


def tokenize(text: str) -> list[str]:
    """Проста токенізація тексту для індексу BM25 (нижній регістр, буквено-цифрові токени)."""
    return re.findall(r"\b[a-z0-9\-]+\b", text.lower())


def bm25_search(
    bm25: BM25Okapi,
    df: pd.DataFrame,
    query: str,
    top_k: int = 20,
) -> list[dict]:
    """Виконує лексичний пошук за алгоритмом BM25 і повертає топ-k кандидатів."""
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(-scores)[:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score <= 0.0:
            continue
        row = df.iloc[idx]
        results.append(
            {
                "id": str(row["id"]),
                "score": score,
                "title": str(row["title"]),
                "year": int(row["year"]),
                "category": str(row["category"]),
            }
        )
    return results


def vector_search(
    index,
    model: SentenceTransformer,
    query: str,
    top_k: int = 20,
) -> list[dict]:
    """Виконує семантичний векторний пошук у Pinecone і повертає топ-k кандидатів."""
    query_vec = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32).tolist()

    res = index.query(vector=query_vec, top_k=top_k, include_metadata=True)
    results = []
    for match in res["matches"]:
        meta = match.get("metadata", {})
        results.append(
            {
                "id": str(match["id"]),
                "score": float(match["score"]),
                "title": str(meta.get("title", "N/A")),
                "year": int(meta.get("year", 0)),
                "category": str(meta.get("category", "N/A")),
            }
        )
    return results


def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    doc_lookup: dict[str, dict],
    k: int = 60,
    top_n: int = 5,
) -> list[dict]:
    """
    Об'єднує ранжовані списки BM25 та Vector Search за формулою RRF:
    RRF_score(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_vector(d))
    """
    rrf_scores: dict[str, float] = {}
    ranks_info: dict[str, dict] = {}

    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        ranks_info.setdefault(doc_id, {})["bm25_rank"] = rank

    for rank, item in enumerate(vector_results, start=1):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        ranks_info.setdefault(doc_id, {})["vec_rank"] = rank

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_n]

    fused_results = []
    for doc_id in sorted_ids:
        info = doc_lookup[doc_id]
        r_info = ranks_info[doc_id]
        fused_results.append(
            {
                "id": doc_id,
                "rrf_score": rrf_scores[doc_id],
                "bm25_rank": r_info.get("bm25_rank", "-"),
                "vec_rank": r_info.get("vec_rank", "-"),
                "title": info["title"],
                "year": info["year"],
                "category": info["category"],
            }
        )
    return fused_results


def print_comparison(
    query_idx: int,
    query: str,
    bm25_top: list[dict],
    vec_top: list[dict],
    hybrid_top: list[dict],
) -> None:
    print(f"\n{'#' * 90}")
    print(f"ЗАПИТ #{query_idx}: \"{query}\"")
    print("#" * 90)

    print("\n--- [1] BM25 (Лексичний пошук за ключовими словами) — Top-5 ---")
    for i, item in enumerate(bm25_top[:5], start=1):
        print(
            f"{i}. [ID: {item['id']}] BM25: {item['score']:.4f} | "
            f"Cat: {item['category']} | {item['title'][:72]}"
        )

    print("\n--- [2] VECTOR SEARCH (Семантичний пошук Pinecone) — Top-5 ---")
    for i, item in enumerate(vec_top[:5], start=1):
        print(
            f"{i}. [ID: {item['id']}] CosSim: {item['score']:.4f} | "
            f"Cat: {item['category']} | {item['title'][:72]}"
        )

    print("\n--- [3] HYBRID SEARCH (Reciprocal Rank Fusion, k=60) — Top-5 ---")
    for i, item in enumerate(hybrid_top[:5], start=1):
        print(
            f"{i}. [ID: {item['id']}] RRF: {item['rrf_score']:.5f} "
            f"(BM25 #{item['bm25_rank']}, Vec #{item['vec_rank']}) | "
            f"Cat: {item['category']} | {item['title'][:60]}"
        )


def main() -> None:
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("Змінну PINECONE_API_KEY не знайдено у .env")

    print("1. Завантаження датасету та побудова локального індексу BM25...")
    df = pd.read_parquet(DATA_PATH)

    # Словник швидкого доступу до метаданих за id
    doc_lookup = {
        str(row.id): {
            "title": str(row.title),
            "year": int(row.year),
            "category": str(row.category),
        }
        for row in df.itertuples(index=False)
    }

    corpus_tokens = [
        tokenize(f"{row.title} {row.abstract}") for row in df.itertuples(index=False)
    ]
    bm25 = BM25Okapi(corpus_tokens)
    print(f"   Індекс BM25 побудовано для {len(corpus_tokens)} документів.")

    print("\n2. Підключення до Pinecone та завантаження моделі SPECTER2...")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)

    print("\n3. Запуск порівняльного тестування на 3 запитах...")
    for idx, query in enumerate(TEST_QUERIES, start=1):
        bm25_candidates = bm25_search(bm25, df, query, top_k=25)
        vec_candidates = vector_search(index, model, query, top_k=25)
        hybrid_top5 = reciprocal_rank_fusion(
            bm25_candidates,
            vec_candidates,
            doc_lookup,
            k=60,
            top_n=5,
        )
        print_comparison(idx, query, bm25_candidates, vec_candidates, hybrid_top5)


if __name__ == "__main__":
    main()