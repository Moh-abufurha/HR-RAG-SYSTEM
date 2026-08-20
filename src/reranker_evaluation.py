from pathlib import Path
import json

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
    / "reranker_results.jsonl"
)

SUMMARY_PATH = (
    EVAL_DIR
    / "reranker_summary.json"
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

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


# ============================================================
# SETTINGS
# ============================================================

RETRIEVER_TOP_K = 10
RERANK_TOP_K = 10


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(
    text: str
):

    return " ".join(
        text.lower().split()
    )


def answer_exists_in_text(
    answer,
    text
):

    return (
        normalize_text(
            answer
        )
        in
        normalize_text(
            text
        )
    )


# ============================================================
# LOAD JSONL
# ============================================================

def load_jsonl(
    path
):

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
# EMBED QUESTIONS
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
# FAISS RETRIEVAL
# ============================================================

def retrieve_batch(
    index,
    metadata,
    query_vectors
):

    scores, indexes = (
        index.search(
            query_vectors,
            RETRIEVER_TOP_K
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
                "retriever_rank":
                    rank,

                "retriever_score":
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
# RERANK ONE QUERY
# ============================================================

def rerank_one(
    reranker,
    question,
    retrieved_results
):

    pairs = [
        [
            question,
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
        :RERANK_TOP_K
    ]


# ============================================================
# FIND ANSWER RANK
# ============================================================

def find_answer_rank(
    expected_answer,
    results,
    rank_field
):

    for item in results:

        if answer_exists_in_text(
            expected_answer,
            item[
                "text"
            ]
        ):

            return item[
                rank_field
            ]

    return None


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    questions,
    retrieved_results,
    reranker
):

    final_results = []

    total = len(
        questions
    )

    for index, (
        question,
        retrieved
    ) in enumerate(
        zip(
            questions,
            retrieved_results
        ),
        start=1
    ):

        print(
            f"[{index:03}/{total}] "
            f"{question['question']}"
        )

        reranked = (
            rerank_one(
                reranker,
                question[
                    "question"
                ],
                retrieved
            )
        )

        expected_answer = (
            question[
                "expected_answer"
            ]
        )

        before_rank = (
            find_answer_rank(
                expected_answer,
                retrieved,
                "retriever_rank"
            )
        )

        after_rank = (
            find_answer_rank(
                expected_answer,
                reranked,
                "reranker_rank"
            )
        )

        final_results.append({
            **question,

            "before_rank":
                before_rank,

            "after_rank":
                after_rank,

            "before_hit_at_1":
                before_rank == 1,

            "before_hit_at_3":
                (
                    before_rank
                    is not None
                    and before_rank <= 3
                ),

            "before_hit_at_5":
                (
                    before_rank
                    is not None
                    and before_rank <= 5
                ),

            "before_hit_at_10":
                (
                    before_rank
                    is not None
                    and before_rank <= 10
                ),

            "after_hit_at_1":
                after_rank == 1,

            "after_hit_at_3":
                (
                    after_rank
                    is not None
                    and after_rank <= 3
                ),

            "after_hit_at_5":
                (
                    after_rank
                    is not None
                    and after_rank <= 5
                ),

            "after_hit_at_10":
                (
                    after_rank
                    is not None
                    and after_rank <= 10
                ),

            "retrieved_results":
                retrieved,

            "reranked_results":
                reranked,
        })

    return final_results


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    results,
    prefix
):

    total = len(
        results
    )

    hit_1 = sum(
        item[
            f"{prefix}_hit_at_1"
        ]
        for item
        in results
    )

    hit_3 = sum(
        item[
            f"{prefix}_hit_at_3"
        ]
        for item
        in results
    )

    hit_5 = sum(
        item[
            f"{prefix}_hit_at_5"
        ]
        for item
        in results
    )

    hit_10 = sum(
        item[
            f"{prefix}_hit_at_10"
        ]
        for item
        in results
    )

    reciprocal_ranks = []

    rank_key = (
        "before_rank"
        if prefix == "before"
        else "after_rank"
    )

    for item in results:

        rank = item[
            rank_key
        ]

        if rank is None:

            reciprocal_ranks.append(
                0.0
            )

        else:

            reciprocal_ranks.append(
                1.0 / rank
            )

    return {
        "hit_at_1":
            hit_1 / total,

        "hit_at_3":
            hit_3 / total,

        "hit_at_5":
            hit_5 / total,

        "hit_at_10":
            hit_10 / total,

        "mrr":
            sum(
                reciprocal_ranks
            )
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
    before_metrics,
    after_metrics,
    total
):

    summary = {
        "total_questions":
            total,

        "before_reranker":
            before_metrics,

        "after_reranker":
            after_metrics,

        "improvement":
            {
                "hit_at_1":
                    after_metrics[
                        "hit_at_1"
                    ]
                    - before_metrics[
                        "hit_at_1"
                    ],

                "hit_at_3":
                    after_metrics[
                        "hit_at_3"
                    ]
                    - before_metrics[
                        "hit_at_3"
                    ],

                "hit_at_5":
                    after_metrics[
                        "hit_at_5"
                    ]
                    - before_metrics[
                        "hit_at_5"
                    ],

                "mrr":
                    after_metrics[
                        "mrr"
                    ]
                    - before_metrics[
                        "mrr"
                    ],
            }
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# REPORT
# ============================================================

def print_report(
    before_metrics,
    after_metrics,
    total
):

    print()
    print("=" * 100)
    print(
        "RERANKER EVALUATION REPORT"
    )
    print("=" * 100)

    print(
        f"Questions: {total}"
    )

    print()

    print(
        "BEFORE RERANKER"
    )

    print(
        f"Hit@1  : "
        f"{before_metrics['hit_at_1'] * 100:.2f}%"
    )

    print(
        f"Hit@3  : "
        f"{before_metrics['hit_at_3'] * 100:.2f}%"
    )

    print(
        f"Hit@5  : "
        f"{before_metrics['hit_at_5'] * 100:.2f}%"
    )

    print(
        f"Hit@10 : "
        f"{before_metrics['hit_at_10'] * 100:.2f}%"
    )

    print(
        f"MRR    : "
        f"{before_metrics['mrr']:.4f}"
    )

    print()

    print(
        "AFTER RERANKER"
    )

    print(
        f"Hit@1  : "
        f"{after_metrics['hit_at_1'] * 100:.2f}%"
    )

    print(
        f"Hit@3  : "
        f"{after_metrics['hit_at_3'] * 100:.2f}%"
    )

    print(
        f"Hit@5  : "
        f"{after_metrics['hit_at_5'] * 100:.2f}%"
    )

    print(
        f"Hit@10 : "
        f"{after_metrics['hit_at_10'] * 100:.2f}%"
    )

    print(
        f"MRR    : "
        f"{after_metrics['mrr']:.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "AUTOMATIC RERANKER EVALUATION"
    )
    print("=" * 100)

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
        "Embedding questions..."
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

    retrieved_results = (
        retrieve_batch(
            index,
            metadata,
            query_vectors
        )
    )

    print(
        "Running reranker..."
    )

    results = (
        evaluate(
            questions,
            retrieved_results,
            reranker
        )
    )

    before_metrics = (
        calculate_metrics(
            results,
            "before"
        )
    )

    after_metrics = (
        calculate_metrics(
            results,
            "after"
        )
    )

    save_jsonl(
        RESULTS_PATH,
        results
    )

    save_summary(
        before_metrics,
        after_metrics,
        len(
            questions
        )
    )

    print_report(
        before_metrics,
        after_metrics,
        len(
            questions
        )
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