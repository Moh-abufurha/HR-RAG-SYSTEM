from pathlib import Path
import json
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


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

MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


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
# LOAD MODEL
# ============================================================

def load_model():

    print(
        f"Loading model: "
        f"{MODEL_NAME}"
    )

    return SentenceTransformer(
        MODEL_NAME
    )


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

    vector = vector.astype(
        "float32"
    )

    return vector


# ============================================================
# SEARCH
# ============================================================

def search(
    index,
    metadata,
    query_vector,
    top_k=5
):

    scores, indexes = (
        index.search(
            query_vector,
            top_k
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
            "rank":
                rank,

            "score":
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
# PRINT RESULTS
# ============================================================

def print_results(
    query,
    results
):

    print()
    print("=" * 100)

    print(
        f"QUERY: {query}"
    )

    print("=" * 100)

    for result in results:

        print()

        print(
            f"RANK {result['rank']}"
        )

        print("-" * 100)

        print(
            f"Score         : "
            f"{result['score']:.6f}"
        )

        print(
            f"FAISS index   : "
            f"{result['faiss_index']}"
        )

        print(
            f"Source        : "
            f"{result['source']}"
        )

        print(
            f"Section       : "
            f"{result['section_id']}"
        )

        print(
            f"Title         : "
            f"{result['section_title']}"
        )

        print(
            f"Pages         : "
            f"{result['page_start']}"
            f"-"
            f"{result['page_end']}"
        )

        print(
            f"Chunk         : "
            f"{result['chunk_index']}"
            f"/"
            f"{result['chunks_in_section']}"
        )

        print(
            f"Word count    : "
            f"{result['word_count']}"
        )

        print()

        preview = (
            result[
                "text"
            ][:1000]
        )

        print(
            "TEXT:"
        )

        print(
            preview
        )

        print()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "HR RAG RETRIEVAL TEST"
    )
    print("=" * 100)

    metadata = (
        load_metadata()
    )

    index = (
        load_index()
    )

    model = (
        load_model()
    )

    print(
        f"Metadata records: "
        f"{len(metadata)}"
    )

    print(
        f"FAISS vectors   : "
        f"{index.ntotal}"
    )

    # --------------------------------------------------------
    # TEST QUERY
    # --------------------------------------------------------

    query = (
        "Who is eligible for vacation benefits?"
    )

    query_vector = (
        embed_query(
            model,
            query
        )
    )

    results = (
        search(
            index,
            metadata,
            query_vector,
            top_k=5
        )
    )

    print_results(
        query,
        results
    )


if __name__ == "__main__":
    main()