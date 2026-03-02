from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1]+")


def _use_openai() -> bool:
    """Retorna True si OPENAI_API_KEY está definida en el entorno."""
    return bool(os.getenv("OPENAI_API_KEY"))

def embed_question(question: str, model: str = "text-embedding-3-small") -> list[float]:
    """Convierte la pregunta a un vector de embedding usando OpenAI.

    Raises:
        RuntimeError: Si OPENAI_API_KEY no está definida.
    """
    if not _use_openai():
        raise RuntimeError("OPENAI_API_KEY no está definida en el entorno.")
    embedder = OpenAIEmbeddings(model=model, max_retries=1, request_timeout=20)
    return embedder.embed_query(question)

def search_similar_chunks(
    question: list[float],
    collection: chromadb.Collection,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Busca los chunks más similares al vector de consulta (k-NN coseno).

    ChromaDB usa HNSW (Approximate Nearest Neighbors) con métrica coseno
    configurada en la colección. Devuelve los `top_k` resultados ordenados
    por distancia ascendente (menor distancia = mayor similitud).

    Args:
        question:   Vector de embedding de la pregunta (dim=1536).
        collection: Colección ChromaDB ya cargada.
        top_k:      Cantidad de chunks a recuperar (recomendado: 2-5).

    Returns:
        Lista de dicts con claves "rank", "text", "metadata" y "distance".
    """
    raw = collection.query(
        query_embeddings=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # desempaquetar [0] porque Chroma devuelve listas de listas
    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    dists = raw["distances"][0]
    return [
        {"rank": i+1, "text": doc, "metadata": meta, "distance": dist}
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists))
    ]    

def generate_answer(
    query: str,
    contexts: list[str],
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    temperature: float = 0.0,
) -> tuple[str, str]:
    """Genera una respuesta fundamentada (grounded) usando el LLM de OpenAI.

    El contexto recuperado se inyecta en el system prompt con etiquetas [D#]
    para que el modelo pueda citar las fuentes. Con temperature=0.0 se
    maximiza la consistencia y se minimizan las alucinaciones.
    """
    prompt = system_prompt or (
        "Eres un asistente de soporte para HRCloud. "
        "REGLA ABSOLUTA: responde UNICAMENTE con la informacion del contexto entregado. "
        "Puedes conectar lenguaje coloquial con terminos formales del contexto "
        "(por ejemplo: 'me echaron' = 'desvinculacion', 'sueldo' = 'remuneracion'). "
        "Si el contexto no contiene informacion suficiente para responder la pregunta, "
        "responde exactamente esto: "
        "'No tengo informacion sobre ese tema en mi base de conocimiento de HRCloud. "
        "Por favor consulta con el equipo de soporte.' "
        "NUNCA uses conocimiento general, NUNCA inventes datos ni procedimientos. "
        "Cuando uses informacion del contexto, cita la fuente con [D#]."
    )
    joined_context = "\n\n".join(f"[D{idx}] {ctx}" for idx, ctx in enumerate(contexts, start=1))

    if _use_openai():
        try:
            llm = ChatOpenAI(
                model=model,
                temperature=temperature,
                timeout=20,
                max_retries=1,
            )
            response = llm.invoke(
                [
                    SystemMessage(content=prompt + "\n\nContexto:\n" + joined_context),
                    HumanMessage(content=query),
                ]
            )
            content = response.content if isinstance(response.content, str) else str(response.content)
            return content.strip(), f"openai:{model}"
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] OpenAI chat failed, using local fallback: {exc}")

    return _fallback_summary(query=query, contexts=contexts), "local:fallback-summary"

def _fallback_summary(query: str, contexts: list[str], max_items: int = 3) -> str:
    """Produce a deterministic local response when LLM calls are unavailable."""
    query_tokens = set(tokenize(query))
    scored_sentences: list[tuple[int, str, int]] = []

    for doc_idx, context in enumerate(contexts, start=1):
        sentences = [segment.strip() for segment in context.split(".") if segment.strip()]
        for sentence in sentences:
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens & sentence_tokens)
            scored_sentences.append((overlap, sentence, doc_idx))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_items = [item for item in scored_sentences if item[0] > 0][:max_items]
    if not top_items:
        top_items = [(0, contexts[0][:220], 1)] if contexts else [(0, "No context available.", 0)]

    bullets = [f"- {sentence.strip()} [D{doc_idx}]" for _, sentence, doc_idx in top_items]
    intro = "Respuesta local fallback (sin llamada a OpenAI):"
    return intro + "\n" + "\n".join(bullets)

def tokenize(text: str) -> list[str]:
    """Simple normalized tokenizer for overlap metrics and routing."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]

def build_response(question: str, answer: str, chunks: list[dict]) -> dict:
    """Construye el JSON de salida con las tres claves requeridas por la rúbrica.

    Returns:
        Dict con "user_question", "system_answer" y "chunks_related".
    """
    return {
        "user_question": question,
        "system_answer": answer,
        "chunks_related": [
            {
                "chunk_id": c["metadata"].get("chunk_index"),
                "text": c["text"],
                "distance": c["distance"],
            }
            for c in chunks
        ],
    }

def save_output(responses: list[dict], path: Path | str = "outputs/sample_queries.json") -> None:
    """Guarda las respuestas en un archivo JSON con formato legible."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(responses, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Salidas guardadas en: {output_path.resolve()}")


SAMPLE_QUESTIONS = [
    "¿Cómo puedo restablecer mi contraseña?",
    "¿Como me puedo pedir vacaciones?",
    "¿Cómo se llaman el empleado de RRHH?",
]

DB_PATH = "data/chroma_db"
COLLECTION_NAME = "hrcloud_faq"


def main() -> None:
    print("=" * 60)
    print("  FAQ Chatbot — Pipeline de consultas")
    print("=" * 60)

    # ── 1. Conectar a la colección existente ──────────────────────
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    print(f"\n[1/4] Colección cargada: '{COLLECTION_NAME}' "
          f"({collection.count()} documentos indexados)")

    responses: list[dict] = []

    for idx, question in enumerate(SAMPLE_QUESTIONS, start=1):
        print(f"\n{'─' * 60}")
        print(f"  Pregunta {idx}: {question}")
        print("─" * 60)

        # ── 2. Embedding de la pregunta ───────────────────────────
        question_vector = embed_question(question)
        print(f"[2/4] Embedding generado (dim={len(question_vector)})")

        # ── 3. Búsqueda vectorial (k-NN, cosine similarity) ───────
        chunks = search_similar_chunks(question_vector, collection, top_k=3)
        print(f"[3/4] Top-{len(chunks)} chunks recuperados:")
        for chunk in chunks:
            preview = chunk["text"][:80].replace("\n", " ")
            print(f"      rank={chunk['rank']}  dist={chunk['distance']:.4f}  "
                  f"→ \"{preview}...\"")

        # ── 4. Generación con LLM ─────────────────────────────────
        contexts = [c["text"] for c in chunks]
        answer, source = generate_answer(question, contexts)
        print(f"[4/4] Respuesta generada (fuente: {source}):")
        print(f"      {answer[:200]}{'...' if len(answer) > 200 else ''}")

        responses.append(build_response(question, answer, chunks))

    # ── 5. Guardar salidas ────────────────────────────────────────
    save_output(responses)
    print("\n✓ Pipeline completo.\n")


def chat() -> None:
    """Modo interactivo: el usuario escribe preguntas y recibe respuestas del RAG.

    Conecta a la coleccion ChromaDB existente y entra en un loop hasta que
    el usuario escriba 'salir', 'exit', 'quit' o presione Ctrl+C.
    """
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    print("=" * 60)
    print("  HRCloud FAQ Chatbot  (escribe 'salir' para terminar)")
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
        print("─" * 60)


if __name__ == "__main__":
    import sys
    if "--chat" in sys.argv:
        chat()
    else:
        main()
