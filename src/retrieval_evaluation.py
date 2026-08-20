from pathlib import Path
import json
import random
import re
import time
from collections import defaultdict

import requests
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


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
    / "retrieval_results_real.jsonl"
)

SUMMARY_PATH = (
    EVAL_DIR
    / "retrieval_summary_real.json"
)


# ============================================================
# SETTINGS
# ============================================================

EMBEDDING_MODEL = (
    "BAAI/bge-small-en-v1.5"
)

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)

NUMBER_OF_QUESTIONS = 50

TOP_K = 10

RANDOM_SEED = 42


# ============================================================
# QUESTION GENERATOR
# ============================================================

# Change this to any model installed in Ollama.
OLLAMA_MODEL = "llama3:latest"

OLLAMA_URL = (
    "http://localhost:11434/api/generate"
)

MAX_GENERATION_ATTEMPTS = 3


# ============================================================
# CHUNK FILTERING
# ============================================================

# Don't generate evaluation questions from
# extremely tiny chunks.
MIN_CHUNK_WORDS = 15

# Avoid huge context to the generator.
MAX_CONTEXT_CHARS = 5000


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    text = text.strip()

    return text


def answer_exists_in_text(
    answer,
    text
):
    """
    Grounding safety check.

    The generated answer must actually
    occur inside the source chunk.
    """

    answer_normalized = (
        normalize_text(
            answer
        )
    )

    text_normalized = (
        normalize_text(
            text
        )
    )

    return (
        answer_normalized
        in text_normalized
    )


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata not found: "
            f"{METADATA_PATH}"
        )

    metadata = []

    with METADATA_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:

                item = json.loads(
                    line
                )

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON on line "
                    f"{line_number}: "
                    f"{error}"
                )

            metadata.append(
                item
            )

    return metadata


# ============================================================
# LOAD FAISS
# ============================================================

def load_index():

    if not INDEX_PATH.exists():

        raise FileNotFoundError(
            f"FAISS index not found: "
            f"{INDEX_PATH}"
        )

    return faiss.read_index(
        str(
            INDEX_PATH
        )
    )


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

def load_embedding_model():

    print(
        f"Loading embedding model: "
        f"{EMBEDDING_MODEL}"
    )

    return SentenceTransformer(
        EMBEDDING_MODEL
    )


# ============================================================
# OLLAMA CHECK
# ============================================================

def check_ollama():

    try:

        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )

        response.raise_for_status()

    except Exception as error:

        raise RuntimeError(
            "\nOllama is not reachable.\n"
            "Make sure Ollama is running.\n\n"
            f"Original error: {error}"
        )

    print(
        "Ollama connection: OK"
    )


# ============================================================
# SELECT SOURCE CHUNKS
# ============================================================

def get_usable_chunks(
    metadata
):

    usable = []

    for item in metadata:

        text = (
            item.get(
                "text",
                ""
            )
            .strip()
        )

        words = len(
            text.split()
        )

        if (
            words
            < MIN_CHUNK_WORDS
        ):
            continue

        # Avoid obviously low-value template text
        if (
            "[INSERT"
            in text.upper()
        ):
            continue

        usable.append(
            item
        )

    return usable


# ============================================================
# BALANCED SAMPLING
# ============================================================

def sample_chunks_balanced(
    chunks,
    target_count
):
    """
    Try to spread evaluation questions
    across different source documents.
    """

    random.seed(
        RANDOM_SEED
    )

    grouped = (
        defaultdict(list)
    )

    for chunk in chunks:

        grouped[
            chunk["source"]
        ].append(
            chunk
        )

    for source in grouped:

        random.shuffle(
            grouped[source]
        )

    selected = []

    sources = list(
        grouped.keys()
    )

    source_positions = {
        source: 0
        for source
        in sources
    }

    while (
        len(selected)
        < target_count
    ):

        progress = False

        random.shuffle(
            sources
        )

        for source in sources:

            position = (
                source_positions[
                    source
                ]
            )

            if (
                position
                >= len(
                    grouped[source]
                )
            ):
                continue

            selected.append(
                grouped[source][position]
            )

            source_positions[
                source
            ] += 1

            progress = True

            if (
                len(selected)
                >= target_count
            ):
                break

        if not progress:
            break

    if (
        len(selected)
        < target_count
    ):

        raise ValueError(
            f"Only {len(selected)} usable "
            f"chunks available for evaluation."
        )

    return selected


# ============================================================
# BUILD GENERATION PROMPT
# ============================================================

def build_generation_prompt(
    chunk
):

    context = (
        chunk["text"]
        [:MAX_CONTEXT_CHARS]
    )

    prompt = f"""
You are creating a retrieval evaluation dataset for an HR policy RAG system.

Create ONE realistic employee question using ONLY the information in the context below.

Rules:

1. The question must sound like something a real employee might ask.
2. Do NOT simply ask "What does the policy say about <section title>?"
3. Do NOT mention the source file name.
4. Do NOT mention the section ID.
5. The answer must be directly supported by the context.
6. The answer must be a SHORT EXACT QUOTE copied from the context.
7. Prefer specific factual questions:
   - amounts
   - eligibility
   - deadlines
   - limits
   - procedures
   - requirements
   - allowed/prohibited actions
   - timing
   - responsibilities
8. Avoid vague questions such as:
   "What should employees know about this?"
9. The question should ideally have one clear answer.
10. Return ONLY valid JSON.

Required format:

{{
  "question": "...",
  "answer": "..."
}}

SECTION TITLE:
{chunk["section_title"]}

CONTEXT:
{context}
"""

    return prompt.strip()


# ============================================================
# CALL OLLAMA
# ============================================================

def call_ollama(
    prompt
):

    payload = {
        "model":
            OLLAMA_MODEL,

        "prompt":
            prompt,

        "stream":
            False,

        "format":
            "json",

        "options": {
            "temperature": 0.2
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    data = response.json()

    raw_response = (
        data[
            "response"
        ]
        .strip()
    )

    return raw_response


# ============================================================
# GENERATE ONE QUESTION
# ============================================================

def generate_question_from_chunk(
    chunk
):

    prompt = (
        build_generation_prompt(
            chunk
        )
    )

    last_error = None

    for attempt in range(
        1,
        MAX_GENERATION_ATTEMPTS + 1
    ):

        try:

            raw = (
                call_ollama(
                    prompt
                )
            )

            generated = (
                json.loads(
                    raw
                )
            )

            question = (
                generated.get(
                    "question",
                    ""
                )
                .strip()
            )

            answer = (
                generated.get(
                    "answer",
                    ""
                )
                .strip()
            )

            if not question:

                raise ValueError(
                    "Empty question"
                )

            if not answer:

                raise ValueError(
                    "Empty answer"
                )

            if not answer_exists_in_text(
                answer,
                chunk["text"]
            ):

                raise ValueError(
                    "Generated answer is not "
                    "an exact quote from context."
                )

            return {
                "question":
                    question,

                "answer":
                    answer,
            }

        except Exception as error:

            last_error = error

            print(
                f"    Retry "
                f"{attempt}/"
                f"{MAX_GENERATION_ATTEMPTS}: "
                f"{error}"
            )

            time.sleep(
                0.5
            )

    print(
        "    SKIPPED: "
        f"{last_error}"
    )

    return None


# ============================================================
# BUILD 100 REAL QUESTIONS
# ============================================================

def build_real_questions(
    metadata,
    target_count
):

    usable = (
        get_usable_chunks(
            metadata
        )
    )

    print(
        f"Usable chunks for question "
        f"generation: {len(usable)}"
    )

    # Select more than 100 because some
    # generations may fail validation.
    requested_candidates = min(
        len(usable),
        target_count + 80
    )

    candidates = (
        sample_chunks_balanced(
            usable,
            requested_candidates
        )
    )

    questions = []

    seen_questions = set()

    for candidate_number, chunk in enumerate(
        candidates,
        start=1
    ):

        if (
            len(questions)
            >= target_count
        ):
            break

        print(
            f"[GENERATE "
            f"{len(questions) + 1:03}/"
            f"{target_count}] "
            f"{chunk['source']} | "
            f"{chunk['section_id']} | "
            f"{chunk['section_title']}"
        )

        generated = (
            generate_question_from_chunk(
                chunk
            )
        )

        if generated is None:
            continue

        question_normalized = (
            normalize_text(
                generated[
                    "question"
                ]
            )
        )

        if (
            question_normalized
            in seen_questions
        ):
            print(
                "    Duplicate question "
                "- skipped"
            )

            continue

        seen_questions.add(
            question_normalized
        )

        questions.append({
            "question_id":
                len(questions) + 1,

            "question":
                generated[
                    "question"
                ],

            "expected_answer":
                generated[
                    "answer"
                ],

            "expected_chunk_id":
                chunk[
                    "chunk_id"
                ],

            "expected_source":
                chunk[
                    "source"
                ],

            "expected_section_id":
                chunk[
                    "section_id"
                ],

            "expected_section_title":
                chunk[
                    "section_title"
                ],
        })

    if (
        len(questions)
        < target_count
    ):

        raise ValueError(
            f"Could only build "
            f"{len(questions)} valid questions."
        )

    return questions


# ============================================================
# SAVE QUESTIONS
# ============================================================

def save_questions(
    questions
):

    EVAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with QUESTIONS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for question in questions:

            file.write(
                json.dumps(
                    question,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )


# ============================================================
# EMBED ALL QUESTIONS AT ONCE
# ============================================================

def embed_questions(
    model,
    questions
):

    query_texts = [
        QUERY_PREFIX
        + item[
            "question"
        ]
        for item
        in questions
    ]

    vectors = model.encode(
        query_texts,

        batch_size=32,

        show_progress_bar=True,

        normalize_embeddings=True,

        convert_to_numpy=True,
    )

    return vectors.astype(
        "float32"
    )


# ============================================================
# RETRIEVE
# ============================================================

def retrieve_batch(
    index,
    metadata,
    query_vectors,
    top_k
):

    scores, indexes = (
        index.search(
            query_vectors,
            top_k
        )
    )

    all_results = []

    for query_position in range(
        len(query_vectors)
    ):

        results = []

        for rank, (
            score,
            faiss_index
        ) in enumerate(
            zip(
                scores[
                    query_position
                ],
                indexes[
                    query_position
                ]
            ),
            start=1
        ):

            faiss_index = int(
                faiss_index
            )

            if faiss_index == -1:
                continue

            item = metadata[
                faiss_index
            ]

            results.append({
                "rank":
                    rank,

                "score":
                    float(
                        score
                    ),

                "faiss_index":
                    faiss_index,

                "chunk_id":
                    item[
                        "chunk_id"
                    ],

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

                "text":
                    item[
                        "text"
                    ],
            })

        all_results.append(
            results
        )

    return all_results


# ============================================================
# ANSWER-BASED RELEVANCE
# ============================================================

def result_contains_answer(
    result,
    expected_answer
):
    """
    Important improvement:

    We no longer require the retrieved
    section ID to exactly match the original
    section.

    If another document contains the same
    correct answer, it is also considered
    relevant.
    """

    return answer_exists_in_text(
        expected_answer,
        result["text"]
    )


def find_answer_rank(
    expected_answer,
    retrieved_results
):

    for result in retrieved_results:

        if result_contains_answer(
            result,
            expected_answer
        ):

            return result[
                "rank"
            ]

    return None


# ============================================================
# EVALUATE
# ============================================================

def evaluate_results(
    questions,
    all_retrieved_results
):

    evaluation_results = []

    for question, retrieved in zip(
        questions,
        all_retrieved_results
    ):

        answer_rank = (
            find_answer_rank(
                question[
                    "expected_answer"
                ],
                retrieved
            )
        )

        evaluation_results.append({
            **question,

            "answer_rank":
                answer_rank,

            "hit_at_1":
                answer_rank == 1,

            "hit_at_3":
                (
                    answer_rank
                    is not None
                    and answer_rank <= 3
                ),

            "hit_at_5":
                (
                    answer_rank
                    is not None
                    and answer_rank <= 5
                ),

            "hit_at_10":
                (
                    answer_rank
                    is not None
                    and answer_rank <= 10
                ),

            "retrieved_results":
                retrieved,
        })

    return evaluation_results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results
):

    with RESULTS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(
    results
):

    total = len(
        results
    )

    hit_1 = sum(
        item[
            "hit_at_1"
        ]
        for item
        in results
    )

    hit_3 = sum(
        item[
            "hit_at_3"
        ]
        for item
        in results
    )

    hit_5 = sum(
        item[
            "hit_at_5"
        ]
        for item
        in results
    )

    hit_10 = sum(
        item[
            "hit_at_10"
        ]
        for item
        in results
    )

    reciprocal_ranks = []

    for item in results:

        rank = item[
            "answer_rank"
        ]

        if rank is None:

            reciprocal_ranks.append(
                0.0
            )

        else:

            reciprocal_ranks.append(
                1.0 / rank
            )

    mrr = (
        sum(
            reciprocal_ranks
        )
        / total
    )

    return {
        "total_questions":
            total,

        "hit_at_1_count":
            hit_1,

        "hit_at_1":
            hit_1 / total,

        "hit_at_3_count":
            hit_3,

        "hit_at_3":
            hit_3 / total,

        "hit_at_5_count":
            hit_5,

        "hit_at_5":
            hit_5 / total,

        "hit_at_10_count":
            hit_10,

        "hit_at_10":
            hit_10 / total,

        "mrr":
            mrr,
    }


# ============================================================
# SAVE SUMMARY
# ============================================================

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
            "hit_at_5"
        ]
    ]

    print()
    print("=" * 100)
    print(
        "QUESTIONS WHERE ANSWER "
        "WAS NOT FOUND IN TOP 5"
    )
    print("=" * 100)

    print(
        f"Count: {len(failed)}"
    )

    for item in failed[:20]:

        print()
        print("-" * 100)

        print(
            f"Question:"
        )

        print(
            item[
                "question"
            ]
        )

        print()

        print(
            f"Expected answer:"
        )

        print(
            item[
                "expected_answer"
            ]
        )

        print()

        print(
            f"Original source:"
        )

        print(
            f"{item['expected_source']} | "
            f"{item['expected_section_id']} | "
            f"{item['expected_section_title']}"
        )

        print()

        if item[
            "retrieved_results"
        ]:

            first = item[
                "retrieved_results"
            ][0]

            print(
                "Rank 1:"
            )

            print(
                f"{first['source']} | "
                f"{first['section_id']} | "
                f"{first['section_title']} | "
                f"score="
                f"{first['score']:.4f}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "CONTENT-GROUNDED RETRIEVAL "
        "EVALUATION"
    )
    print("=" * 100)

    EVAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = (
        load_metadata()
    )

    print(
        f"Metadata records : "
        f"{len(metadata)}"
    )

    # --------------------------------------------------------
    # Check question generator
    # --------------------------------------------------------

    check_ollama()

    print(
        f"Question model   : "
        f"{OLLAMA_MODEL}"
    )

    print()

    # --------------------------------------------------------
    # Generate 100 grounded questions
    # --------------------------------------------------------

    questions = (
        build_real_questions(
            metadata,
            NUMBER_OF_QUESTIONS
        )
    )

    save_questions(
        questions
    )

    print()

    print(
        f"Generated questions: "
        f"{len(questions)}"
    )

    print(
        f"Saved to:"
    )

    print(
        QUESTIONS_PATH
    )

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    index = (
        load_index()
    )

    if (
        index.ntotal
        != len(metadata)
    ):

        raise ValueError(
            "FAISS vector count and "
            "metadata count do not match."
        )

    embedding_model = (
        load_embedding_model()
    )

    print()

    print(
        "Embedding 100 questions..."
    )

    query_vectors = (
        embed_questions(
            embedding_model,
            questions
        )
    )

    print(
        "Running FAISS retrieval..."
    )

    all_retrieved = (
        retrieve_batch(
            index,
            metadata,
            query_vectors,
            TOP_K
        )
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = (
        evaluate_results(
            questions,
            all_retrieved
        )
    )

    save_results(
        results
    )

    metrics = (
        calculate_metrics(
            results
        )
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
        "REAL RETRIEVAL "
        "EVALUATION REPORT"
    )
    print("=" * 100)

    print(
        f"Total questions : "
        f"{metrics['total_questions']}"
    )

    print()

    print(
        f"Hit@1  : "
        f"{metrics['hit_at_1_count']}"
        f"/"
        f"{metrics['total_questions']} "
        f"= "
        f"{metrics['hit_at_1'] * 100:.2f}%"
    )

    print(
        f"Hit@3  : "
        f"{metrics['hit_at_3_count']}"
        f"/"
        f"{metrics['total_questions']} "
        f"= "
        f"{metrics['hit_at_3'] * 100:.2f}%"
    )

    print(
        f"Hit@5  : "
        f"{metrics['hit_at_5_count']}"
        f"/"
        f"{metrics['total_questions']} "
        f"= "
        f"{metrics['hit_at_5'] * 100:.2f}%"
    )

    print(
        f"Hit@10 : "
        f"{metrics['hit_at_10_count']}"
        f"/"
        f"{metrics['total_questions']} "
        f"= "
        f"{metrics['hit_at_10'] * 100:.2f}%"
    )

    print(
        f"MRR    : "
        f"{metrics['mrr']:.4f}"
    )

    print_failures(
        results
    )

    print()

    print(
        "Questions saved to:"
    )

    print(
        QUESTIONS_PATH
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