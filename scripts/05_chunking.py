import os
import re
import time
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_PATH = "data/arxiv_subset.parquet"
MODEL_NAME = "allenai/specter2_base"
DIMENSION = 768
METRIC = "cosine"
TOP_N_PAPERS = 30
BATCH_SIZE = 100

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"


def fixed_size_chunking(text: str, chunk_size: int = 350, overlap: int = 70) -> list[str]:
    """
    Розбиває текст на фіксовані фрагменти довжиною ~chunk_size символів
    із перекриттям overlap символів (вирівнюючи межі по пробілах).
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Якщо не дійшли до кінця тексту, шукаємо найближчий пробіл ліворуч, щоб не різати слово
        if end < text_len:
            space_idx = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if space_idx != -1:
                end = space_idx

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Наступний старт із урахуванням overlap
        next_start = max(end - overlap, start + 1)
        if next_start > 0 and text[next_start - 1] != " ":
            next_space = text.find(" ", next_start)
            if next_space != -1 and next_space < end:
                next_start = next_space + 1
        start = next_start

    return chunks


def split_into_sentences(text: str) -> list[str]:
    """Просте та надійне розбиття англомовного наукового тексту на речення."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunking(
    text: str,
    model: SentenceTransformer,
    similarity_threshold: float = 0.78,
    max_chunk_chars: int = 600,
) -> list[str]:
    """
    Семантичний чанкінг: об'єднує послідовні речення в один чанк, доки
    косинусна схожість між сусідніми реченнями вища за similarity_threshold
    і загальна довжина чанка не перевищує max_chunk_chars.
    """
    sentences = split_into_sentences(text)
    if len(sentences) <= 1:
        return sentences if sentences else [text.strip()]

    sent_embeddings = model.encode(
        sentences,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    chunks = []
    current_sentences = [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        # Оскільки ембеддинги нормалізовані, скалярний добуток == cosine similarity
        sim = float(np.dot(sent_embeddings[i - 1], sent_embeddings[i]))
        next_sent = sentences[i]

        if sim >= similarity_threshold and (current_len + len(next_sent) + 1) <= max_chunk_chars:
            current_sentences.append(next_sent)
            current_len += len(next_sent) + 1
        else:
            chunks.append(" ".join(current_sentences))
            current_sentences = [next_sent]
            current_len = len(next_sent)

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def ensure_index(pc: Pinecone, index_name: str) -> None:
    """Створює serverless-індекс у Pinecone, якщо він ще не існує."""
    existing = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"   Створення індексу '{index_name}' (dim={DIMENSION}, metric={METRIC})...")
        pc.create_index(
            name=index_name,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
        print(f"   Індекс '{index_name}' готовий.")
    else:
        print(f"   Індекс '{index_name}' вже існує.")


def upsert_chunks(
    pc: Pinecone,
    index_name: str,
    chunk_records: list[dict],
    model: SentenceTransformer,
) -> None:
    """Генерує ембеддинги для чанків та батчами завантажує їх у Pinecone."""
    ensure_index(pc, index_name)
    index = pc.Index(index_name)

    texts = [rec["chunk_text"] for rec in chunk_records]
    embeddings = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    vectors = []
    for rec, vec in zip(chunk_records, embeddings):
        vectors.append(
            {
                "id": rec["chunk_id"],
                "values": vec.tolist(),
                "metadata": {
                    "paper_id": rec["paper_id"],
                    "title": rec["title"],
                    "chunk_index": rec["chunk_index"],
                    "chunk_text": rec["chunk_text"],
                    "year": rec["year"],
                    "category": rec["category"],
                    "strategy": rec["strategy"],
                },
            }
        )

    for i in tqdm(range(0, len(vectors), BATCH_SIZE), desc=f"Upsert -> {index_name}"):
        index.upsert(vectors=vectors[i : i + BATCH_SIZE])


def query_chunk_index(pc: Pinecone, index_name: str, query_vec: list[float], top_k: int = 5) -> None:
    """Виконує пошук по індексу чанків і виводить знайдені фрагменти."""
    index = pc.Index(index_name)
    res = index.query(vector=query_vec, top_k=top_k, include_metadata=True)

    print(f"\n{'=' * 80}")
    print(f"РЕЗУЛЬТАТИ ПОШУКУ В ІНДЕКСІ '{index_name}' (top_k={top_k})")
    print("=" * 80)

    for rank, match in enumerate(res["matches"], start=1):
        meta = match.get("metadata", {})
        print(
            f"{rank}. [Chunk ID: {match['id']}] Score: {match['score']:.6f} | "
            f"Paper: {meta.get('paper_id')} (chunk #{meta.get('chunk_index')})"
        )
        print(f"   Title: {meta.get('title')}")
        print(f"   Text:  {meta.get('chunk_text')}")


def main() -> None:
    load_dotenv()
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("Змінну PINECONE_API_KEY не знайдено у .env")

    print(f"1. Відбір {TOP_N_PAPERS} найдовших анотацій із {DATA_PATH}...")
    df = pd.read_parquet(DATA_PATH)
    df["abstract_len"] = df["abstract"].astype(str).str.len()
    longest_df = df.sort_values(by="abstract_len", ascending=False).head(TOP_N_PAPERS).copy()

    print(
        f"   Довжина анотацій у вибірці: від {longest_df['abstract_len'].min()} "
        f"до {longest_df['abstract_len'].max()} символів "
        f"(середня: {longest_df['abstract_len'].mean():.1f})."
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n2. Завантаження моделі {MODEL_NAME} на '{device}'...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    print("\n3. Розбиття 30 найдовших анотацій двома стратегіями...")
    fixed_records = []
    semantic_records = []

    for row in longest_df.itertuples(index=False):
        paper_id = str(row.id)
        abstract = str(row.abstract)

        # Стратегія 1: Fixed-size chunking
        f_chunks = fixed_size_chunking(abstract, chunk_size=350, overlap=70)
        for idx, ch_text in enumerate(f_chunks):
            fixed_records.append(
                {
                    "chunk_id": f"{paper_id}_fixed_{idx}",
                    "paper_id": paper_id,
                    "title": str(row.title),
                    "chunk_index": idx,
                    "chunk_text": ch_text,
                    "year": int(row.year),
                    "category": str(row.category),
                    "strategy": "fixed",
                }
            )

        # Стратегія 2: Semantic chunking
        s_chunks = semantic_chunking(abstract, model=model, similarity_threshold=0.78)
        for idx, ch_text in enumerate(s_chunks):
            semantic_records.append(
                {
                    "chunk_id": f"{paper_id}_sem_{idx}",
                    "paper_id": paper_id,
                    "title": str(row.title),
                    "chunk_index": idx,
                    "chunk_text": ch_text,
                    "year": int(row.year),
                    "category": str(row.category),
                    "strategy": "semantic",
                }
            )

    print(
        f"   Fixed-size chunking: створено {len(fixed_records)} чанків "
        f"(середня довжина: {np.mean([len(r['chunk_text']) for r in fixed_records]):.1f} символів)."
    )
    print(
        f"   Semantic chunking:   створено {len(semantic_records)} чанків "
        f"(середня довжина: {np.mean([len(r['chunk_text']) for r in semantic_records]):.1f} символів)."
    )

    print("\n4. Завантаження чанків у Pinecone...")
    pc = Pinecone(api_key=api_key)
    upsert_chunks(pc, INDEX_FIXED, fixed_records, model)
    upsert_chunks(pc, INDEX_SEMANTIC, semantic_records, model)

    print("\n5. Очікування синхронізації індексів...")
    time.sleep(5)
    print(f"   Статистика '{INDEX_FIXED}':    {pc.Index(INDEX_FIXED).describe_index_stats()}")
    print(f"   Статистика '{INDEX_SEMANTIC}': {pc.Index(INDEX_SEMANTIC).describe_index_stats()}")

    # Формуємо тестовий запит за тематикою однієї з найдовших статей
    sample_title = longest_df.iloc[0]["title"]
    query_text = f"theoretical analysis and mathematical properties of {sample_title}"
    print(f"\n6. Тестовий пошуковий запит по чанках:\n   \"{query_text}\"")

    query_vec = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32).tolist()

    query_chunk_index(pc, INDEX_FIXED, query_vec, top_k=5)
    query_chunk_index(pc, INDEX_SEMANTIC, query_vec, top_k=5)


if __name__ == "__main__":
    main()