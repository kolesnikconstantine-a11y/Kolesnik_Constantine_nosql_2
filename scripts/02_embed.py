import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Файл {DATA_PATH} не знайдено. Спочатку запустіть scripts/01_prepare_data.py"
        )

    print(f"1. Завантаження датасету з {DATA_PATH}...")
    df = pd.read_parquet(DATA_PATH)
    print(f"   Завантажено статей: {len(df)}")

    # Формування вхідного тексту згідно з вимогами SPECTER2: title [SEP] abstract
    texts = (df["title"].astype(str) + " [SEP] " + df["abstract"].astype(str)).tolist()

    # Вибір пристрою (GPU за наявності, інакше CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"2. Завантаження моделі {MODEL_NAME} на пристрій '{device}'...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    print(f"3. Генерація ембеддингів (batch_size={BATCH_SIZE}, normalize=True)...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Приведення до стандартного float32 (оптимально для Pinecone та економії пам'яті)
    embeddings = embeddings.astype(np.float32)

    # Валідація форми та L2-нормалізації
    norms = np.linalg.norm(embeddings, axis=1)
    print("\n4. Валідація результатів:")
    print(f"   Форма масиву (shape): {embeddings.shape}")
    print(f"   Тип даних (dtype):    {embeddings.dtype}")
    print(f"   Мінімальна L2-норма:  {norms.min():.6f}")
    print(f"   Максимальна L2-норма: {norms.max():.6f}")

    assert embeddings.shape == (len(df), 768), (
        f"Очікувалась розмірність ({len(df)}, 768), отримано {embeddings.shape}"
    )
    assert np.allclose(norms, 1.0, atol=1e-5), (
        "Помилка нормалізації: L2-норма векторів не дорівнює 1.0!"
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(OUTPUT_PATH, embeddings)
    file_size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print(f"\n5. Готово! Ембеддинги збережено у '{OUTPUT_PATH}' ({file_size_mb:.2f} МБ).")


if __name__ == "__main__":
    main()