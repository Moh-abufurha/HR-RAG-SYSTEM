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


# ============================================================
# LOAD FAISS
# ============================================================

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

        if index_id == -1:
            continue

        item = metadata[
            int(index_id)
        ]

        results.append({
            "retriever_rank":
                rank,

            "retriever_score":
                float(
                    score
                ),

            "faiss_index":
                int(
                    index_id
                ),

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

    return reranked


# ============================================================
# PRINT RESULTS
# ============================================================

def print_retriever_results(
    results
):

    print()
    print("=" * 100)
    print(
        "FAISS TOP 10"
    )
    print("=" * 100)

    for item in results:

        print(
            f"Rank "
            f"{item['retriever_rank']:>2} | "
            f"Score "
            f"{item['retriever_score']:.4f} | "
            f"{item['source']} | "
            f"{item['section_id']} | "
            f"{item['section_title']}"
        )


def print_reranked_results(
    results
):

    print()
    print("=" * 100)
    print(
        "RERANKED RESULTS"
    )
    print("=" * 100)

    for item in results[
        :FINAL_TOP_K
    ]:

        print()

        print(
            f"Reranker Rank : "
            f"{item['reranker_rank']}"
        )

        print(
            f"Reranker Score: "
            f"{item['reranker_score']:.4f}"
        )

        print(
            f"Original Rank : "
            f"{item['retriever_rank']}"
        )

        print(
            f"FAISS Score   : "
            f"{item['retriever_score']:.4f}"
        )

        print(
            f"Source        : "
            f"{item['source']}"
        )

        print(
            f"Section       : "
            f"{item['section_id']}"
        )

        print(
            f"Title         : "
            f"{item['section_title']}"
        )

        print()

        print(
            "TEXT:"
        )

        print(
            item[
                "text"
            ][:1000]
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "HR RAG RERANKER TEST"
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

    query = (
        "Who is eligible for vacation benefits?"
    )

    print()

    print(
        f"QUERY: {query}"
    )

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

    print_retriever_results(
        retrieved
    )

    reranked = (
        rerank(
            reranker,
            query,
            retrieved
        )
    )

    print_reranked_results(
        reranked
    )


if __name__ == "__main__":
    main()