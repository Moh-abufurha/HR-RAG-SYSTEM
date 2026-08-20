from pathlib import Path
import json
import requests
import faiss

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
# LOAD METADATA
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
# LOAD MODELS
# ============================================================

def load_embedding_model():

    print(
        f"Loading embedding model: "
        f"{EMBEDDING_MODEL}"
    )

    return SentenceTransformer(
        EMBEDDING_MODEL
    )


def load_reranker():

    print(
        f"Loading reranker: "
        f"{RERANKER_MODEL}"
    )

    return CrossEncoder(
        RERANKER_MODEL
    )


def load_index():

    return faiss.read_index(
        str(
            INDEX_PATH
        )
    )


# ============================================================
# EMBED QUERY
# ============================================================

def embed_query(
    model,
    query
):

    query_text = (
        QUERY_PREFIX
        + query
    )

    vector = model.encode(
        [query_text],

        normalize_embeddings=True,

        convert_to_numpy=True,
    )

    return vector.astype(
        "float32"
    )


# ============================================================
# RETRIEVE TOP 10
# ============================================================

def retrieve(
    index,
    metadata,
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
# RERANK TOP 10
# ============================================================

def rerank(
    reranker,
    query,
    retrieved_results
):

    pairs = [
        [
            query,
            item["text"]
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

    for result in reranked_results:

        block = (
            f"[SOURCE {result['reranker_rank']}]\n"
            f"File: {result['source']}\n"
            f"Section: {result['section_id']}\n"
            f"Title: {result['section_title']}\n"
            f"Pages: {result['page_start']}"
            f"-{result['page_end']}\n\n"
            f"{result['text']}"
        )

        blocks.append(
            block
        )

    return "\n\n" + (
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
    query,
    context
):

    prompt = f"""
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
7. Include the source file and section used for the answer.
8. Do not mention retrieval scores, embeddings, FAISS, reranking, or internal system details.

USER QUESTION:
{query}

CONTEXT:
{context}

FINAL ANSWER:
"""

    return prompt.strip()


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

    if response.status_code != 200:

        raise RuntimeError(
            f"Ollama failed.\n"
            f"Status: "
            f"{response.status_code}\n"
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
# DEBUG RETRIEVAL
# ============================================================

def print_retrieval_debug(
    results
):

    print()
    print("=" * 100)
    print(
        "FINAL CONTEXT SENT TO LLM"
    )
    print("=" * 100)

    for item in results:

        print()

        print(
            f"Rerank Rank : "
            f"{item['reranker_rank']}"
        )

        print(
            f"Score       : "
            f"{item['reranker_score']:.4f}"
        )

        print(
            f"Source      : "
            f"{item['source']}"
        )

        print(
            f"Section     : "
            f"{item['section_id']}"
        )

        print(
            f"Title       : "
            f"{item['section_title']}"
        )


# ============================================================
# ANSWER QUERY
# ============================================================

def answer_query(
    query,
    embedding_model,
    reranker,
    index,
    metadata
):

    query_vector = (
        embed_query(
            embedding_model,
            query
        )
    )

    retrieved = (
        retrieve(
            index,
            metadata,
            query_vector
        )
    )

    reranked = (
        rerank(
            reranker,
            query,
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
            query,
            context
        )
    )

    answer = (
        call_llm(
            prompt
        )
    )

    return (
        answer,
        reranked
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "HR RAG SYSTEM"
    )
    print("=" * 100)

    metadata = (
        load_metadata()
    )

    index = (
        load_index()
    )

    embedding_model = (
        load_embedding_model()
    )

    reranker = (
        load_reranker()
    )

    print()
    print(
        "System ready."
    )

    print(
        "Type 'exit' to quit."
    )

    while True:

        print()
        print("-" * 100)

        query = input(
            "Ask HR: "
        ).strip()

        if not query:
            continue

        if query.lower() in {
            "exit",
            "quit",
        }:

            break

        answer, reranked = (
            answer_query(
                query,
                embedding_model,
                reranker,
                index,
                metadata
            )
        )

        print_retrieval_debug(
            reranked
        )

        print()
        print("=" * 100)
        print(
            "FINAL ANSWER"
        )
        print("=" * 100)

        print(
            answer
        )


if __name__ == "__main__":
    main()