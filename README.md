# HRCloud FAQ Chatbot — Sistema RAG de Soporte al Cliente

## Descripcion del proyecto

Este proyecto implementa un chatbot inteligente de soporte para preguntas frecuentes (FAQ) basado en la arquitectura **RAG (Retrieval-Augmented Generation)**. El sistema procesa la documentacion interna de HRCloud, la divide en fragmentos semanticos, genera representaciones vectoriales de cada fragmento y los almacena en una base de datos vectorial. Ante cada pregunta de un usuario, recupera los fragmentos mas relevantes y los usa como contexto para que un LLM genere una respuesta precisa y fundamentada, sin necesidad de reentrenar el modelo.

**Por que RAG?** Permite responder con informacion privada y actualizada del dominio (documentacion HRCloud) sin fine-tuning costoso. Ademas, al devolver los chunks fuente junto con la respuesta, el sistema es transparente y auditable.

---

## Estructura del proyecto

```
PI2/
├── data/
│   └── faq_document.txt       # Documento fuente con 24+ FAQs de HRCloud
├── outputs/
│   └── sample_queries.json    # 3 ejemplos de consulta-respuesta en JSON
├── src/
│   ├── __init__.py
│   ├── build_index.py         # Pipeline de indexacion (chunking + embeddings + ChromaDB)
│   ├── query.py               # Pipeline de consulta (embed + busqueda + LLM)
│   └── evaluator.py           # Agente evaluador de calidad (bonus)
├── main.py                    # Punto de entrada: indexacion + chatbot + evaluacion
├── .env.example               # Plantilla de variables de entorno
├── requirements.txt           # Dependencias con versiones pinadas
└── README.md
```

---

## Setup

**Requisitos:** Python 3.12+

### Paso 1 — Clonar el repositorio e instalar dependencias

```bash
git clone <url-del-repo>
cd PI2
pip install -r requirements.txt
```

### Paso 2 — Configurar la API key de OpenAI

```bash
cp .env.example .env
# Editar .env y agregar tu clave:
export OPENAI_API_KEY=sk-...
```

O directamente en el archivo `.env`:

```
OPENAI_API_KEY=sk-tu-clave-aqui
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
```

### Paso 3 — Ejecutar el sistema completo

```bash
python main.py
```

Este comando verifica si la base de datos ya existe; si no, la construye automaticamente. Luego lanza el chatbot interactivo con evaluacion de calidad en tiempo real.

Para construir solo el indice vectorial (sin chatbot):

```bash
python src/build_index.py
```

Salida esperada:

```
Chunks generados:        29
Dimension del embedding: 1536
Primer chunk ID:         faq_001
Texto del primer chunk:  HRCloud – Base de Conocimiento de Soporte al Cliente...
Coleccion guardada con 29 documentos
```

---

## Uso

### Modo todo-en-uno (recomendado)

Construye la base de datos si no existe, lanza el chatbot y evalua cada respuesta automaticamente:

```bash
python main.py
```

Opciones:

```bash
python main.py              # chatbot + evaluacion de calidad
python main.py --no-eval    # chatbot sin evaluacion (mas rapido)
python main.py --reindex    # fuerza re-indexacion aunque ya exista la DB
```

Ejemplo de sesion con evaluacion:

```
[Indexacion] Base de datos encontrada, saltando indexacion.

============================================================
  HRCloud FAQ Chatbot
  (evaluacion de calidad activada)
  Escribe 'salir' para terminar
============================================================
  Base de conocimiento: 29 chunks indexados

Tu pregunta: ¿Cómo solicito vacaciones?
Respuesta: Para solicitar vacaciones, el empleado genera una solicitud
desde su portal personal. Se notifica al gerente para revisión...

  Puntaje RAG: 9/10
  Razon:       Los chunks son directamente relevantes...
────────────────────────────────────────────────────────────
Tu pregunta: salir
Cerrando chatbot. ¡Hasta luego!
```

Para salir escribe `salir`, `exit`, `quit` o presiona `Ctrl+C`.

### Comandos individuales

```bash
# Solo indexacion
python src/build_index.py

# Solo chatbot interactivo (sin evaluacion)
python src/query.py --chat

# Solo evaluacion de las salidas guardadas
python src/evaluator.py
```

### Ejecutar el pipeline batch de consultas

```bash
python src/query.py
```

El script procesa las preguntas de ejemplo definidas en `SAMPLE_QUESTIONS` y guarda los resultados en `outputs/sample_queries.json`.

### Formato de salida JSON

Cada respuesta tiene exactamente estas tres claves:

```json
{
  "user_question": "¿Como puedo restablecer mi contrasena?",
  "system_answer": "Para restablecer tu contrasena, usa la opcion 'Olvide mi contrasena'...",
  "chunks_related": [
    {
      "chunk_id": 20,
      "text": "Usa la opcion 'Olvide mi contrasena' para generar un link de recuperacion...",
      "distance": 0.5156
    }
  ]
}
```

### Ejecutar el agente evaluador (bonus)

```bash
python src/evaluator.py
```

Evalua cada respuesta del archivo `outputs/sample_queries.json` y devuelve un puntaje 0-10 con justificacion.

---

## Decisiones tecnicas

### Estrategia de chunking

Se utiliza **`RecursiveCharacterTextSplitter`** con `chunk_size=300` caracteres y `chunk_overlap=30`. Este metodo intenta cortar primero por parrafos (`\n\n`), luego por saltos de linea (`\n`) y finalmente por espacios, preservando la coherencia semantica de cada fragmento FAQ. El solapamiento de 30 caracteres garantiza que el contexto entre fragmentos adyacentes no se pierda por completo. Con el documento de HRCloud esto produce 29 chunks distintos, todos en el rango de 50-500 tokens requerido.

### Metodo de busqueda vectorial

Se usa **k-NN con similitud coseno** via ChromaDB (indice HNSW). La distancia coseno es idonea para embeddings de texto porque mide orientacion del vector y no magnitud, lo que hace comparables fragmentos de distinta longitud. HNSW (Hierarchical Navigable Small World) es un algoritmo ANN que escala eficientemente a millones de vectores manteniendo alta precision. Se recuperan `top_k=3` chunks por consulta, dentro del rango 2-5 recomendado por la rubrica.

---

## Dependencias principales

| Libreria | Version | Uso |
|---|---|---|
| `openai` | 2.24.0 | API de embeddings y chat |
| `langchain-openai` | 1.1.10 | Wrappers para OpenAI |
| `langchain-text-splitters` | 1.1.1 | RecursiveCharacterTextSplitter |
| `chromadb` | 1.5.2 | Base de datos vectorial persistente |
| `python-dotenv` | 1.2.2 | Carga de variables de entorno |
