"""Pipeline de indexación RAG para el chatbot de soporte de HRCloud.

Etapas:
  1. load_document()       -> carga el txt fuente
  2. chunk_document()      -> divide en chunks semánticos (≥20)
  3. generate_embeddings() -> genera vectores con OpenAI
  4. save_index()          -> persiste en ChromaDB
  5. main()                -> orquesta las 4 etapas
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# ---------------------------------------------------------------------------
# Etapa 1: Carga del documento
# ---------------------------------------------------------------------------

def load_document(path: Path | str) -> str:
    """Lee el documento fuente y devuelve el texto crudo.

    Args:
        path: Ruta al archivo .txt (acepta str o Path).

    Returns:
        Contenido completo del archivo como string.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ValueError: Si el archivo está vacío.
    """
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"El archivo {file_path} no existe")
    if not text.strip():
        raise ValueError("El documento está vacío.")
    return text


# ---------------------------------------------------------------------------
# Etapa 2: Chunking semántico
# ---------------------------------------------------------------------------

def chunk_document(
    text: str,
) -> list[dict[str, Any]]:
    """Divide el texto en chunks usando RecursiveCharacterTextSplitter.

    Estrategia: tamaño fijo con solapamiento (chunk_size=300, chunk_overlap=30).
    Los separadores recursivos (\n\n, \n, " ") preservan párrafos y oraciones
    antes de cortar en posiciones arbitrarias, lo que mantiene el contexto
    semántico de cada fragmento FAQ.

    Args:
        text: Texto crudo del documento.

    Returns:
        Lista de dicts con claves "id", "text" y "metadata".
        Ejemplo de un elemento::

            {
                "id": "faq_001",
                "text": "1. ¿Qué es HRCloud? ...",
                "metadata": {"chunk_index": 1, "source": "faq_document.txt"}
            }

    Raises:
        ValueError: Si se generan menos de 20 chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30,
        length_function=len,
    )
    documents = splitter.create_documents([text])
    chunks = [
        {
            "id": f"faq_{idx:03d}",
            "text": doc.page_content,
            "metadata": {"chunk_index": idx, "source": "faq_document.txt"},
        }
        for idx, doc in enumerate(documents, start=1)
    ]
    if len(chunks) < 20:
        raise ValueError(f"Se generaron solo {len(chunks)} chunks, se requieren al menos 20.")
    return chunks


# ---------------------------------------------------------------------------
# Etapa 3: Generación de embeddings
# ---------------------------------------------------------------------------

def generate_embeddings(
    chunks: list[dict[str, Any]],
    model: str = "text-embedding-3-small",
) -> list[dict[str, Any]]:
    """Genera embeddings para todos los chunks usando la API de OpenAI.

    Usa OpenAIEmbeddings (langchain_openai). La API key se toma de la
    variable de entorno OPENAI_API_KEY cargada desde .env.

    Args:
        chunks: Lista de chunks producida por chunk_document().
        model:  Modelo de embeddings de OpenAI.

    Returns:
        Los mismos chunks con la key "embedding" añadida (list[float]).

    Raises:
        RuntimeError: Si OPENAI_API_KEY no está definida.
        ValueError: Si la cantidad de embeddings no coincide con la de chunks.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no está definida en el entorno.")

    texts = [chunk["text"] for chunk in chunks]
    embedder = OpenAIEmbeddings(model=model)
    vectors = embedder.embed_documents(texts)

    if len(vectors) != len(chunks):
        raise ValueError(
            f"Mismatch: {len(vectors)} embeddings para {len(chunks)} chunks."
        )

    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector

    return chunks


# ---------------------------------------------------------------------------
# Etapa 4: Almacenamiento en ChromaDB
# ---------------------------------------------------------------------------

def save_index(
    chunks: list[dict[str, Any]],
    persist_dir: Path | str = "data/chroma_db",
    collection_name: str = "hrcloud_faq",
) -> chromadb.Collection:
    """Persiste los chunks y sus embeddings en una colección ChromaDB.

    Usa chromadb.PersistentClient para guardar en disco. Si la colección
    ya existe, la recrea para asegurar idempotencia (útil en re-indexaciones).

    Args:
        chunks:          Lista de chunks enriquecidos con embeddings.
        persist_dir:     Directorio donde ChromaDB guardará los datos.
        collection_name: Nombre de la colección dentro de ChromaDB.

    Returns:
        La colección ChromaDB lista para consultas.
    """

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))

    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=[chunk["embedding"] for chunk in chunks],
    )
    return collection


# ---------------------------------------------------------------------------
# Orquestador principal
# ---------------------------------------------------------------------------

def main() -> None:
    """Ejecuta el pipeline de indexación completo de punta a punta.

    Flujo:
      txt -> chunks -> embeddings -> ChromaDB persistente

    Imprime estadísticas al finalizar:
      - Número total de chunks generados.
      - Dimensión del primer embedding.
      - Nombre de la colección y cantidad de documentos indexados.
    """
    text = load_document("data/faq_document.txt")
    chunks = chunk_document(text)
    embeddings = generate_embeddings(chunks)

    print(f"Chunks generados:        {len(chunks)}")
    print(f"Dimensión del embedding: {len(embeddings[0]['embedding'])}")
    print(f"Primer chunk ID:         {embeddings[0]['id']}")
    print(f"Texto del primer chunk:  {embeddings[0]['text'][:80]}...")

    collection = save_index(embeddings)
    print(f"Coleccion guardada con {collection.count()} documentos")


if __name__ == "__main__":
    main()
