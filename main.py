"""Punto de entrada principal del FAQ Chatbot de HRCloud.

Orquesta las tres etapas del sistema:
  1. Indexacion (solo si la base de datos no existe aun)
  2. Chatbot interactivo por consola
  3. Evaluacion de calidad de cada respuesta (0-10)

Uso:
    python main.py              # modo chatbot + evaluacion
    python main.py --no-eval    # chatbot sin evaluacion (mas rapido)
    python main.py --reindex    # fuerza re-indexacion aunque ya exista la DB
"""

from __future__ import annotations

import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from src.build_index import (
    chunk_document,
    generate_embeddings,
    load_document,
    save_index,
)
from src.evaluator import evaluate_response
from src.query import (
    build_response,
    embed_question,
    generate_answer,
    search_similar_chunks,
)

load_dotenv()

DB_PATH = "data/chroma_db"
COLLECTION_NAME = "hrcloud_faq"
FAQ_PATH = "data/faq_document.txt"


def _db_exists() -> bool:
    """Devuelve True si la coleccion ChromaDB ya fue creada."""
    db_dir = Path(DB_PATH)
    if not db_dir.exists():
        return False
    try:
        client = chromadb.PersistentClient(path=DB_PATH)
        col = client.get_collection(name=COLLECTION_NAME)
        return col.count() > 0
    except Exception:
        return False


def build_knowledge_base() -> None:
    """Ejecuta el pipeline de indexacion completo."""
    print("\n[Indexacion] Construyendo base de conocimiento...")
    text = load_document(FAQ_PATH)
    chunks = chunk_document(text)
    chunks = generate_embeddings(chunks)
    collection = save_index(chunks)
    print(f"[Indexacion] Listo: {collection.count()} chunks indexados.\n")


def run_chat(with_eval: bool = True) -> None:
    """Loop interactivo: pregunta → RAG → respuesta → evaluacion opcional."""
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    print("=" * 60)
    print("  HRCloud FAQ Chatbot")
    if with_eval:
        print("  (evaluacion de calidad activada)")
    print("  Escribe 'salir' para terminar")
    print("=" * 60)
    print(f"  Base de conocimiento: {collection.count()} chunks indexados\n")

    while True:
        try:
            question = input("Tu pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCerrando chatbot. ¡Hasta luego!")
            break

        if not question:
            continue
        if question.lower() in {"salir", "exit", "quit"}:
            print("Cerrando chatbot. ¡Hasta luego!")
            break

        question_vector = embed_question(question)
        chunks = search_similar_chunks(question_vector, collection, top_k=3)
        contexts = [c["text"] for c in chunks]
        answer, _ = generate_answer(question, contexts)

        print(f"\nRespuesta: {answer}\n")

        if with_eval:
            response = build_response(question, answer, chunks)
            result = evaluate_response(
                question=response["user_question"],
                answer=response["system_answer"],
                chunks=response["chunks_related"],
            )
            print(f"  Puntaje RAG: {result['score']}/10")
            print(f"  Razon:       {result['reason']}")

        print("─" * 60)


def main() -> None:
    force_reindex = "--reindex" in sys.argv
    with_eval = "--no-eval" not in sys.argv

    if force_reindex or not _db_exists():
        build_knowledge_base()
    else:
        print("[Indexacion] Base de datos encontrada, saltando indexacion.")
        print("             (usa --reindex para forzar re-indexacion)\n")

    run_chat(with_eval=with_eval)


if __name__ == "__main__":
    main()
