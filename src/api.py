from pathlib import Path
import json
import requests
import faiss

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
)

FAISS_DIR = (
    PROJECT_ROOT
    / "data"
    / "faiss"
)

METADATA_PATH = (
    EMBEDDINGS_DIR
    / "metadata.jsonl"
)

INDEX_PATH = (
    FAISS_DIR
    / "hr_rag.index"
)


# ============================================================
# MODELS
# ============================================================

EMBEDDING_MODEL = (
    "BAAI/bge-small-en-v1.5"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

LLM_MODEL = (
    "llama3:latest"
)

OLLAMA_URL = (
    "http://localhost:11434/api/generate"
)

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


# ============================================================
# SETTINGS
# ============================================================

RETRIEVER_TOP_K = 10
FINAL_TOP_K = 3


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="HR RAG API",
    description=(
        "HR policy question-answering system "
        "using FAISS, reranking, and Llama 3."
    ),
    version="1.0.0",
)


# ============================================================
# REQUEST MODEL
# ============================================================

class AskRequest(BaseModel):
    question: str


# ============================================================
# LOAD DATA
# ============================================================

def load_metadata():

    metadata = []

    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            metadata.append(
                json.loads(
                    line
                )
            )

    return metadata


# ============================================================
# LOAD MODELS ONCE
# ============================================================

print("Loading metadata...")
metadata = load_metadata()

print("Loading FAISS index...")
index = faiss.read_index(
    str(
        INDEX_PATH
    )
)

print("Loading embedding model...")
embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Loading reranker...")
reranker = CrossEncoder(
    RERANKER_MODEL
)

print("HR RAG API ready.")


# ============================================================
# EMBED QUERY
# ============================================================

def embed_query(
    query
):

    query_text = (
        QUERY_PREFIX
        + query
    )

    vector = embedding_model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return vector.astype(
        "float32"
    )


# ============================================================
# RETRIEVE
# ============================================================

def retrieve(
    query_vector
):

    scores, indexes = (
        index.search(
            query_vector,
            RETRIEVER_TOP_K
        )
    )

    results = []

    for rank, (
        score,
        index_id
    ) in enumerate(
        zip(
            scores[0],
            indexes[0]
        ),
        start=1
    ):

        index_id = int(
            index_id
        )

        if index_id == -1:
            continue

        item = metadata[
            index_id
        ]

        results.append({
            "retriever_rank":
                rank,

            "retriever_score":
                float(
                    score
                ),

            "faiss_index":
                index_id,

            **item,
        })

    return results


# ============================================================
# RERANK
# ============================================================

def rerank_results(
    query,
    retrieved_results
):

    pairs = [
        [
            query,
            item[
                "text"
            ]
        ]
        for item
        in retrieved_results
    ]

    scores = reranker.predict(
        pairs
    )

    reranked = []

    for item, score in zip(
        retrieved_results,
        scores
    ):

        reranked.append({
            **item,

            "reranker_score":
                float(
                    score
                ),
        })

    reranked = sorted(
        reranked,
        key=lambda x:
            x[
                "reranker_score"
            ],
        reverse=True
    )

    for rank, item in enumerate(
        reranked,
        start=1
    ):

        item[
            "reranker_rank"
        ] = rank

    return reranked[
        :FINAL_TOP_K
    ]


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(
    reranked_results
):

    blocks = []

    for item in reranked_results:

        block = (
            f"[SOURCE {item['reranker_rank']}]\n"
            f"File: {item['source']}\n"
            f"Section: {item['section_id']}\n"
            f"Title: {item['section_title']}\n"
            f"Pages: {item['page_start']}"
            f"-{item['page_end']}\n\n"
            f"{item['text']}"
        )

        blocks.append(
            block
        )

    return (
        "\n\n"
        + "=" * 80
        + "\n\n"
    ).join(
        blocks
    )


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(
    question,
    context
):

    return f"""
You are an HR policy assistant.

Answer the user's question using ONLY the provided context.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent or assume information.
3. If the answer is not supported by the context, say:
   "I could not find this information in the available HR documents."
4. If multiple sources contain relevant information, combine them carefully.
5. If sources conflict, clearly state that the documents contain different information.
6. Keep the answer concise but complete.
7. Mention the relevant source file and section.
8. Do not mention embeddings, FAISS, reranking, or internal system details.

USER QUESTION:
{question}

CONTEXT:
{context}

FINAL ANSWER:
""".strip()


# ============================================================
# CALL LLM
# ============================================================

def call_llm(
    prompt
):

    payload = {
        "model":
            LLM_MODEL,

        "prompt":
            prompt,

        "stream":
            False,

        "options": {
            "temperature":
                0.1
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    if (
        response.status_code
        != 200
    ):

        raise RuntimeError(
            f"Ollama failed. "
            f"Status: "
            f"{response.status_code}. "
            f"Response: "
            f"{response.text}"
        )

    data = (
        response.json()
    )

    return (
        data[
            "response"
        ]
        .strip()
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status":
            "ok",

        "indexed_chunks":
            int(
                index.ntotal
            ),

        "embedding_model":
            EMBEDDING_MODEL,

        "reranker_model":
            RERANKER_MODEL,

        "llm_model":
            LLM_MODEL,
    }


# ============================================================
# ASK ENDPOINT
# ============================================================

@app.post("/ask")
def ask(
    request: AskRequest
):

    question = (
        request.question
        .strip()
    )

    if not question:

        return {
            "error":
                "Question cannot be empty."
        }

    query_vector = (
        embed_query(
            question
        )
    )

    retrieved = (
        retrieve(
            query_vector
        )
    )

    reranked = (
        rerank_results(
            question,
            retrieved
        )
    )

    context = (
        build_context(
            reranked
        )
    )

    prompt = (
        build_prompt(
            question,
            context
        )
    )

    answer = (
        call_llm(
            prompt
        )
    )

    sources = []

    for item in reranked:

        sources.append({
            "source":
                item[
                    "source"
                ],

            "section_id":
                item[
                    "section_id"
                ],

            "section_title":
                item[
                    "section_title"
                ],

            "page_start":
                item[
                    "page_start"
                ],

            "page_end":
                item[
                    "page_end"
                ],

            "reranker_rank":
                item[
                    "reranker_rank"
                ],

            "reranker_score":
                item[
                    "reranker_score"
                ],
        })

    return {
        "question":
            question,

        "answer":
            answer,

        "sources":
            sources,
    }