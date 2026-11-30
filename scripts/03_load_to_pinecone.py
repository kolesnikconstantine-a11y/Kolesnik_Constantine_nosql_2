import os
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

DATA_PATH = "data/arxiv_subset.parquet"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
DIMENSION = 768
METRIC = "cosine"
BATCH_SIZE = 100


def main() -> None:
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError(
            "Змінну PINECONE_API_KEY не знайдено. Перевірте файл .env у корені проєкту."
        )

    if not os.path.exists(DATA_PATH) or not os.path.exists(EMBEDDINGS_PATH):
        raise FileNotFoundError(
            f"Не знайдено {DATA_PATH} або {EMBEDDINGS_PATH}. Спочатку виконайте кроки 1.1 та 1.3."
        )

    print("1. Завантаження датасету та ембеддингів...")
    df = pd.read_parquet(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    assert len(df) == len(embeddings), (
        f"Невідповідність кількості записів: {len(df)} статей vs {len(embeddings)} векторів."
    )
    print(f"   Готово до завантаження: {len(df)} записів (розмірність {embeddings.shape[1]}).")

    print(f"\n2. Підключення до Pinecone та перевірка індексу '{INDEX_NAME}'...")
    pc = Pinecone(api_key=api_key)

    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"   Створення нового serverless-індексу '{INDEX_NAME}' (dim={DIMENSION}, metric={METRIC})...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",  # Стандартний регіон для безкоштовного плану Pinecone Starter
            ),
        )
        # Очікування повної ініціалізації індексу
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("   Очікування готовності індексу...")
            time.sleep(2)
        print("   Індекс успішно створено та готовий до роботи!")
    else:
        print(f"   Індекс '{INDEX_NAME}' вже існує — використовуємо наявний.")

    index = pc.Index(INDEX_NAME)

    print(f"\n3. Батчеве завантаження векторів із метаданими (batch_size={BATCH_SIZE})...")
    records = []
    for row, vec in zip(df.itertuples(index=False), embeddings):
        records.append(
            {
                "id": str(row.id),
                "values": vec.tolist(),
                "metadata": {
                    "title": str(row.title),
                    "abstract_preview": str(row.abstract)[:500],
                    "authors": str(row.authors),
                    "year": int(row.year),
                    "category": str(row.category),
                },
            }
        )

    for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Upsert batches"):
        batch = records[i : i + BATCH_SIZE]
        index.upsert(vectors=batch)

    # Невелика пауза для оновлення eventual consistency статистики індексу
    print("\n4. Очікування синхронізації статистики індексу...")
    time.sleep(5)

    stats = index.describe_index_stats()
    print("\n5. Статистика індексу (describe_index_stats):")
    print(stats)


if __name__ == "__main__":
    main()