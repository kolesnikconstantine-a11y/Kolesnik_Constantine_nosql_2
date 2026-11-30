import os
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/arxiv_subset.parquet"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

# Тестові запити для перевірки семантичного пошуку
TEST_QUERIES = [
    "transformer attention mechanism for natural language processing",
    "quantum entanglement and bell inequality experiments",
    "deep reinforcement learning for robotic manipulation",
]


def print_pinecone_results(matches: list, header: str) -> None:
    print(f"\n{'=' * 80}")
    print(header)
    print("=" * 80)

    if not matches:
        print("Результатів не знайдено (порожній список).")
        return

    for rank, match in enumerate(matches, start=1):
        meta = match.get("metadata", {})
        title = meta.get("title", "N/A")
        year = meta.get("year", "N/A")
        category = meta.get("category", "N/A")
        preview = meta.get("abstract_preview", "")[:200]
        score = match.get("score", 0.0)

        print(f"{rank}. [ID: {match['id']}] Score: {score:.6f} | Year: {year} | Cat: {category}")
        print(f"   Title:    {title}")
        print(f"   Abstract: {preview}...")


def compare_local_metrics(
    query_vec: np.ndarray,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    top_k: int = 5,
) -> None:
    print(f"\n{'=' * 80}")
    print("3. ЛОКАЛЬНЕ ПОРІВНЯННЯ МЕТРИК (Cosine vs Dot Product vs L2-Distance)")
    print("=" * 80)

    # 1. Dot product: (N, 768) @ (768,) -> (N,)
    dot_scores = embeddings @ query_vec

    # 2. Cosine similarity: (a . b) / (||a|| * ||b||)
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec)
    cosine_scores = dot_scores / np.clip(norms, a_min=1e-12, a_max=None)

    # 3. Euclidean (L2) distance: ||a - b||_2 (чим менше значення, тим ближчий вектор)
    l2_distances = np.linalg.norm(embeddings - query_vec, axis=1)

    # Сортування індексів
    top_cosine_idx = np.argsort(-cosine_scores)[:top_k]
    top_dot_idx = np.argsort(-dot_scores)[:top_k]
    top_l2_idx = np.argsort(l2_distances)[:top_k]  # За зростанням відстані

    metrics_summary = [
        ("COSINE SIMILARITY (більше = краще)", top_cosine_idx, cosine_scores),
        ("DOT PRODUCT (більше = краще)", top_dot_idx, dot_scores),
        ("L2-DISTANCE / EUCLIDEAN (менше = краще)", top_l2_idx, l2_distances),
    ]

    for metric_name, indices, values in metrics_summary:
        print(f"\n--- {metric_name} ---")
        for rank, idx in enumerate(indices, start=1):
            row = df.iloc[idx]
            print(
                f"{rank}. [ID: {row['id']}] Value: {values[idx]:.6f} | "
                f"Year: {row['year']} | Title: {str(row['title'])[:75]}..."
            )

    # Перевірка збігу порядку топ-5 результатів між усіма трьома метриками
    same_order = np.array_equal(top_cosine_idx, top_dot_idx) and np.array_equal(
        top_cosine_idx, top_l2_idx
    )
    print(f"\nПорядок топ-{top_k} ідентичний для всіх трьох метрик: {same_order}")


def main() -> None:
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("Змінну PINECONE_API_KEY не знайдено у .env")

    print("Ініціалізація Pinecone, датасету та моделі...")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)

    df = pd.read_parquet(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)

    # Обираємо один із тестових запитів
    query_text = TEST_QUERIES[0]
    print(f"\nТестовий запит: \"{query_text}\"")

    # Векторизуємо запит із L2-нормалізацією
    query_vec = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    # 1. Чистий семантичний пошук (top_k=5)
    res_semantic = index.query(
        vector=query_vec.tolist(),
        top_k=5,
        include_metadata=True,
    )
    print_pinecone_results(
        res_semantic["matches"],
        f"1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК (top_k=5)\nЗапит: '{query_text}'",
    )

    # 2A. Фільтрація — Приклад A: останні 5 років та категорія cs.LG
    filter_a = {
        "$and": [
            {"year": {"$gte": 2021}},
            {"category": {"$eq": "cs.LG"}},
        ]
    }
    res_filter_a = index.query(
        vector=query_vec.tolist(),
        top_k=5,
        filter=filter_a,
        include_metadata=True,
    )
    print_pinecone_results(
        res_filter_a["matches"],
        "2A. ПОШУК ІЗ ФІЛЬТРАЦІЄЮ — Приклад A (year >= 2021 AND category == 'cs.LG')",
    )

    # 2B. Фільтрація — Приклад B: статті до 2015 року без обмеження за категорією
    filter_b = {"year": {"$lt": 2015}}
    res_filter_b = index.query(
        vector=query_vec.tolist(),
        top_k=5,
        filter=filter_b,
        include_metadata=True,
    )
    print_pinecone_results(
        res_filter_b["matches"],
        "2B. ПОШУК ІЗ ФІЛЬТРАЦІЄЮ — Приклад B (year < 2015, будь-яка категорія)",
    )

    # 3. Локальне порівняння метрик cosine, dot product та L2-distance
    compare_local_metrics(query_vec, embeddings, df, top_k=5)


if __name__ == "__main__":
    main()