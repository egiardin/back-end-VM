import json
import os
from pathlib import Path
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from sentence_transformers import SentenceTransformer

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def chunk_text(
    text: str, chunk_size: int = 1200, overlap: int = 200
) -> list[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def generate_rag_file(markdown_path: Path, output_json_path: Path) -> Path:
    if not markdown_path.exists():
        raise FileNotFoundError(f"{markdown_path} introuvable.")

    from sentence_transformers import SentenceTransformer

    # Le modèle n'est chargé qu'une seule fois
    if not hasattr(generate_rag_file, "embedding_model"):
        print("   ↳ Chargement du modèle local d'embeddings...")
        generate_rag_file.embedding_model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            device="cpu",
        )

    with open(markdown_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    chunks = chunk_text(raw_text)
    print(f"   ↳ {len(chunks)} blocs à vectoriser...")

    batch_size = 32
    rag_data = []

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]

        embeddings = generate_rag_file.embedding_model.encode(
            batch_chunks,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        for chunk, embedding in zip(batch_chunks, embeddings):
            rag_data.append(
                {
                    "text": chunk,
                    "vector": embedding.tolist(),
                }
            )

        print(
            f"   ↳ Progression vectorisation : "
            f"{min(i + batch_size, len(chunks))}/{len(chunks)}"
        )

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(rag_data, f, ensure_ascii=False)

    print(f"   ↳ ✓ {output_json_path.name} généré ({len(rag_data)} vecteurs)")
    return output_json_path
