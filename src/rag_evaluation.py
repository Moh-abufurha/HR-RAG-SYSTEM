from pathlib import Path
import json
import re

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
)

import faiss
import requests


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

EVAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
)

METADATA_PATH = (
    EMBEDDINGS_DIR
    / "metadata.jsonl"
)

INDEX_PATH = (
    FAISS_DIR
    / "hr_rag.index"
)

QUESTIONS_PATH = (
    EVAL_DIR
    / "evaluation_questions_real.jsonl"
)

RESULTS_PATH = (
    EVAL_DIR
    / "rag_results.jsonl"
)

SUMMARY_PATH = (
    EVAL_DIR
    / "rag_summary.json"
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
    "http://host.docker.internal:11434/api/generate"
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
# LOAD JSONL
# ============================================================

def load_jsonl(path):

    items = []

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            items.append(
                json.loads(
                    line
                )
            )

    return items


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# LOAD COMPONENTS
# ============================================================

def load_index():

    return faiss.read_index(
        str(
            INDEX_PATH
        )
    )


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
# RETRIEVE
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
# RERANK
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
    results
):

    blocks = []

    for item in results:

        block = (
            f"[SOURCE {item['reranker_rank']}]\n"
            f"File: {item['source']}\n"
            f"Section: {item['section_id']}\n"
            f"Title: {item['section_title']}\n\n"
            f"{item['text']}"
        )

        blocks.append(
            block
        )

    separator = (
        "\n\n"
        + "=" * 80
        + "\n\n"
    )

    return separator.join(
        blocks
    )


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(
    query,
    context
):

    return f"""
You are an HR policy assistant.

Answer the question using ONLY the provided context.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent information.
3. Answer the exact question asked.
4. If the answer is not supported by the context, say:
   "I could not find this information in the available HR documents."
5. Keep the answer concise and factual.
6. Mention the relevant source file and section.
7. Do not mention embeddings, FAISS, retrieval, reranking, or internal system details.

QUESTION:
{query}

CONTEXT:
{context}

ANSWER:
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
                0.0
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
# SIMPLE CORRECTNESS
# ============================================================

def expected_answer_in_generated(
    expected_answer,
    generated_answer
):

    expected = (
        normalize_text(
            expected_answer
        )
    )

    generated = (
        normalize_text(
            generated_answer
        )
    )

    return (
        expected
        in generated
    )


# ============================================================
# CONTEXT SUPPORT
# ============================================================

def expected_answer_in_context(
    expected_answer,
    reranked_results
):

    expected = (
        normalize_text(
            expected_answer
        )
    )

    for item in reranked_results:

        text = (
            normalize_text(
                item[
                    "text"
                ]
            )
        )

        if expected in text:

            return True

    return False


# ============================================================
# ANSWER ONE QUESTION
# ============================================================

def run_rag(
    question,
    embedding_model,
    reranker,
    index,
    metadata
):

    query_vector = (
        embed_query(
            embedding_model,
            question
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

    return (
        answer,
        reranked
    )


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    questions,
    embedding_model,
    reranker,
    index,
    metadata
):

    results = []

    total = len(
        questions
    )

    for i, item in enumerate(
        questions,
        start=1
    ):

        question = (
            item[
                "question"
            ]
        )

        expected_answer = (
            item[
                "expected_answer"
            ]
        )

        print(
            f"[{i:03}/{total}] "
            f"{question}"
        )

        generated_answer, reranked = (
            run_rag(
                question,
                embedding_model,
                reranker,
                index,
                metadata
            )
        )

        exact_support = (
            expected_answer_in_context(
                expected_answer,
                reranked
            )
        )

        exact_correct = (
            expected_answer_in_generated(
                expected_answer,
                generated_answer
            )
        )

        results.append({
            **item,

            "generated_answer":
                generated_answer,

            "expected_answer_found_in_context":
                exact_support,

            "expected_answer_found_in_generated":
                exact_correct,

            "top_context":
                reranked,
        })

    return results


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    results
):

    total = len(
        results
    )

    answer_in_context = sum(
        item[
            "expected_answer_found_in_context"
        ]
        for item
        in results
    )

    answer_in_generated = sum(
        item[
            "expected_answer_found_in_generated"
        ]
        for item
        in results
    )

    return {
        "total_questions":
            total,

        "retrieval_support_count":
            answer_in_context,

        "retrieval_support_rate":
            answer_in_context
            / total,

        "exact_answer_count":
            answer_in_generated,

        "exact_answer_rate":
            answer_in_generated
            / total,
    }


# ============================================================
# SAVE
# ============================================================

def save_jsonl(
    path,
    items
):

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for item in items:

            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )


def save_summary(
    metrics
):

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# PRINT FAILURES
# ============================================================

def print_failures(
    results
):

    failed = [
        item
        for item
        in results
        if not item[
            "expected_answer_found_in_generated"
        ]
    ]

    print()
    print("=" * 100)
    print(
        "ANSWERS NEEDING REVIEW"
    )
    print("=" * 100)

    print(
        f"Count: "
        f"{len(failed)}"
    )

    for item in failed[:20]:

        print()
        print("-" * 100)

        print(
            "QUESTION:"
        )

        print(
            item[
                "question"
            ]
        )

        print()

        print(
            "EXPECTED:"
        )

        print(
            item[
                "expected_answer"
            ]
        )

        print()

        print(
            "GENERATED:"
        )

        print(
            item[
                "generated_answer"
            ]
        )

        print()

        print(
            f"Expected answer "
            f"in context: "
            f"{item['expected_answer_found_in_context']}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "END-TO-END RAG EVALUATION"
    )
    print("=" * 100)

    EVAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = (
        load_jsonl(
            METADATA_PATH
        )
    )

    questions = (
        load_jsonl(
            QUESTIONS_PATH
        )
    )

    print(
        f"Metadata records : "
        f"{len(metadata)}"
    )

    print(
        f"Questions        : "
        f"{len(questions)}"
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
        "Running full RAG evaluation..."
    )

    results = (
        evaluate(
            questions,
            embedding_model,
            reranker,
            index,
            metadata
        )
    )

    metrics = (
        calculate_metrics(
            results
        )
    )

    save_jsonl(
        RESULTS_PATH,
        results
    )

    save_summary(
        metrics
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print(
        "FINAL RAG EVALUATION REPORT"
    )
    print("=" * 100)

    print(
        f"Questions:"
        f" "
        f"{metrics['total_questions']}"
    )

    print()

    print(
        f"Expected answer in Top-3 context:"
        f" "
        f"{metrics['retrieval_support_count']}"
        f"/"
        f"{metrics['total_questions']}"
        f" = "
        f"{metrics['retrieval_support_rate'] * 100:.2f}%"
    )

    print(
        f"Expected answer in generated answer:"
        f" "
        f"{metrics['exact_answer_count']}"
        f"/"
        f"{metrics['total_questions']}"
        f" = "
        f"{metrics['exact_answer_rate'] * 100:.2f}%"
    )

    print_failures(
        results
    )

    print()

    print(
        "Results saved to:"
    )

    print(
        RESULTS_PATH
    )

    print()

    print(
        "Summary saved to:"
    )

    print(
        SUMMARY_PATH
    )


if __name__ == "__main__":
    main()