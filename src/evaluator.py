"""Agente evaluador de calidad para el chatbot RAG de HRCloud.

Evalua cada respuesta generada considerando tres dimensiones:
  1. Relevancia de chunks: ¿los chunks recuperados responden a la pregunta?
  2. Grounding (fidelidad): ¿la respuesta usa informacion de los chunks?
  3. Completitud: ¿la respuesta cubre completamente la pregunta?

El evaluador devuelve un dict con "score" (0-10) y "reason" (justificacion
de al menos 50 caracteres con observaciones especificas).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

EVALUATOR_SYSTEM_PROMPT = """Eres un evaluador experto de sistemas RAG (Retrieval-Augmented Generation).
Recibirás una pregunta de usuario, la respuesta generada por el sistema y los chunks de contexto usados.

Tu tarea es evaluar la calidad de la respuesta en una escala de 0 a 10, considerando estas tres dimensiones:

1. RELEVANCIA DE CHUNKS (0-3 pts): ¿Los chunks recuperados contienen información relevante para la pregunta?
   - 3: Todos los chunks son directamente relevantes.
   - 2: La mayoría son relevantes, alguno es tangencial.
   - 1: Solo uno o ninguno es relevante.
   - 0: Los chunks no tienen relación con la pregunta.

2. GROUNDING / FIDELIDAD (0-4 pts): ¿La respuesta está fundamentada en los chunks? ¿Evita alucinaciones?
   - 4: La respuesta usa fielmente la información de los chunks, sin inventar datos.
   - 3: Usa los chunks pero agrega algún dato no presente en ellos.
   - 2: Usa parcialmente los chunks, hay información inventada.
   - 1: La respuesta ignora los chunks en gran medida.
   - 0: La respuesta contradice o ignora completamente los chunks.

3. COMPLETITUD (0-3 pts): ¿La respuesta cubre completamente la pregunta?
   - 3: Responde todos los aspectos de la pregunta.
   - 2: Responde los aspectos principales pero omite detalles.
   - 1: Respuesta parcial o superficial.
   - 0: No responde la pregunta.

Devuelve ÚNICAMENTE un JSON válido con este formato exacto:
{
  "score": <entero 0-10>,
  "reason": "<justificación específica de al menos 80 caracteres>"
}

El "reason" debe mencionar los tres criterios evaluados con observaciones específicas del contenido."""


def evaluate_response(
    question: str,
    answer: str,
    chunks: list[dict[str, Any]],
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Evalua la calidad de una respuesta RAG y retorna un puntaje con justificacion.

    Args:
        question: Pregunta original del usuario.
        answer:   Respuesta generada por el sistema RAG.
        chunks:   Lista de chunks recuperados (dicts con clave "text").
        model:    Modelo LLM para la evaluacion.

    Returns:
        Dict con:
            - "score": entero de 0 a 10.
            - "reason": string de >= 50 caracteres con justificacion especifica.

    Raises:
        RuntimeError: Si OPENAI_API_KEY no esta definida.
        ValueError:   Si la respuesta del LLM no es JSON valido.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY no esta definida en el entorno.")

    chunks_text = "\n\n".join(
        f"[Chunk {i+1}]: {c.get('text', '')}"
        for i, c in enumerate(chunks)
    )

    user_message = (
        f"PREGUNTA DEL USUARIO:\n{question}\n\n"
        f"RESPUESTA DEL SISTEMA:\n{answer}\n\n"
        f"CHUNKS RECUPERADOS:\n{chunks_text}"
    )

    llm = ChatOpenAI(model=model, temperature=0.0, max_retries=1, timeout=30)
    response = llm.invoke(
        [
            SystemMessage(content=EVALUATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]
    )

    raw = response.content if isinstance(response.content, str) else str(response.content)

    try:
        result = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"El evaluador no devolvio JSON valido: {raw!r}") from exc

    score = int(result.get("score", 0))
    reason = str(result.get("reason", ""))

    if not (0 <= score <= 10):
        raise ValueError(f"Score fuera de rango [0-10]: {score}")
    if len(reason) < 50:
        raise ValueError(f"Razon demasiado corta ({len(reason)} chars): {reason!r}")

    return {"score": score, "reason": reason}


def evaluate_batch(
    responses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evalua una lista de respuestas RAG y retorna las evaluaciones.

    Args:
        responses: Lista de dicts con claves "user_question", "system_answer"
                   y "chunks_related" (formato de outputs/sample_queries.json).

    Returns:
        Lista de dicts con "question", "score" y "reason".
    """
    results = []
    for resp in responses:
        evaluation = evaluate_response(
            question=resp["user_question"],
            answer=resp["system_answer"],
            chunks=resp["chunks_related"],
        )
        results.append(
            {
                "question": resp["user_question"],
                "score": evaluation["score"],
                "reason": evaluation["reason"],
            }
        )
    return results


SAMPLE_QUERIES_PATH = "outputs/sample_queries.json"


def main() -> None:
    """Evalua las respuestas guardadas en outputs/sample_queries.json."""
    queries_path = Path(SAMPLE_QUERIES_PATH)
    if not queries_path.exists():
        raise FileNotFoundError(
            f"No se encontro {queries_path}. "
            "Ejecuta primero: python src/query.py"
        )

    with queries_path.open(encoding="utf-8") as f:
        responses = json.load(f)

    print("=" * 60)
    print("  Agente Evaluador — Calidad de respuestas RAG")
    print("=" * 60)

    evaluations = evaluate_batch(responses)

    total_score = 0
    for eval_result in evaluations:
        print(f"\nPregunta: {eval_result['question']}")
        print(f"Puntaje:  {eval_result['score']}/10")
        print(f"Razon:    {eval_result['reason']}")
        total_score += eval_result["score"]

    avg = total_score / len(evaluations) if evaluations else 0
    print(f"\n{'─' * 60}")
    print(f"Puntaje promedio: {avg:.1f}/10")
    print("─" * 60)


if __name__ == "__main__":
    main()
