from pathlib import Path
import json
import numpy as np
import faiss


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
)

EMBEDDINGS_PATH = (
    EMBEDDINGS_DIR
    / "embeddings.npy"
)

METADATA_PATH = (
    EMBEDDINGS_DIR
    / "metadata.jsonl"
)

FAISS_DIR = (
    PROJECT_ROOT
    / "data"
    / "faiss"
)

INDEX_PATH = (
    FAISS_DIR
    / "hr_rag.index"
)

INDEX_INFO_PATH = (
    FAISS_DIR
    / "index_info.json"
)


# ============================================================
# LOAD EMBEDDINGS
# ============================================================

def load_embeddings():

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: "
            f"{EMBEDDINGS_PATH}"
        )

    embeddings = np.load(
        EMBEDDINGS_PATH
    )

    embeddings = embeddings.astype(
        "float32"
    )

    return embeddings


# ============================================================
# LOAD METADATA
# ============================================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: "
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
                    f"Invalid metadata JSON "
                    f"on line {line_number}: "
                    f"{error}"
                )

            metadata.append(
                item
            )

    return metadata


# ============================================================
# VALIDATE INPUTS
# ============================================================

def validate_inputs(
    embeddings,
    metadata
):

    print()
    print("=" * 100)
    print("FAISS INPUT VALIDATION")
    print("=" * 100)

    print(
        f"Embedding rows      : "
        f"{embeddings.shape[0]}"
    )

    print(
        f"Embedding dimension : "
        f"{embeddings.shape[1]}"
    )

    print(
        f"Metadata records    : "
        f"{len(metadata)}"
    )

    if (
        embeddings.ndim
        != 2
    ):
        raise ValueError(
            "Embeddings must be "
            "a 2D matrix."
        )

    if (
        embeddings.shape[0]
        != len(metadata)
    ):
        raise ValueError(
            "Embedding count and "
            "metadata count do not match."
        )

    if np.isnan(
        embeddings
    ).any():

        raise ValueError(
            "NaN values found "
            "in embeddings."
        )

    if np.isinf(
        embeddings
    ).any():

        raise ValueError(
            "Infinite values found "
            "in embeddings."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-3
    ):

        raise ValueError(
            "Embeddings are not normalized."
        )

    print()
    print(
        "STATUS: FAISS INPUT "
        "VALIDATION PASSED"
    )


# ============================================================
# BUILD INDEX
# ============================================================

def build_index(
    embeddings
):
    """
    IndexFlatIP = exact inner-product search.

    Because vectors are normalized:
    inner product ≈ cosine similarity.
    """

    dimension = (
        embeddings.shape[1]
    )

    index = (
        faiss.IndexFlatIP(
            dimension
        )
    )

    index.add(
        embeddings
    )

    return index


# ============================================================
# VALIDATE INDEX
# ============================================================

def validate_index(
    index,
    embeddings
):

    print()
    print("=" * 100)
    print("FAISS INDEX VALIDATION")
    print("=" * 100)

    print(
        f"Index dimension : "
        f"{index.d}"
    )

    print(
        f"Vectors indexed : "
        f"{index.ntotal}"
    )

    if (
        index.d
        != embeddings.shape[1]
    ):

        raise ValueError(
            "FAISS dimension mismatch."
        )

    if (
        index.ntotal
        != embeddings.shape[0]
    ):

        raise ValueError(
            "FAISS vector count mismatch."
        )

    # --------------------------------------------------------
    # Self-search sanity check
    # --------------------------------------------------------

    sample_count = min(
        5,
        embeddings.shape[0]
    )

    sample_vectors = (
        embeddings[
            :sample_count
        ]
    )

    scores, indexes = (
        index.search(
            sample_vectors,
            1
        )
    )

    print()
    print(
        "SELF-SEARCH TEST"
    )

    print("-" * 100)

    for i in range(
        sample_count
    ):

        returned_index = int(
            indexes[i][0]
        )

        score = float(
            scores[i][0]
        )

        print(
            f"Query vector {i} "
            f"-> returned {returned_index} "
            f"| score={score:.6f}"
        )

        if returned_index != i:

            raise ValueError(
                "Self-search failed."
            )

    print()
    print(
        "STATUS: FAISS INDEX "
        "VALIDATION PASSED"
    )


# ============================================================
# SAVE INDEX
# ============================================================

def save_index(
    index,
    embeddings,
    metadata
):

    FAISS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(
            INDEX_PATH
        )
    )

    info = {
        "index_type":
            "IndexFlatIP",

        "metric":
            "inner_product",

        "normalized_embeddings":
            True,

        "vector_count":
            int(
                embeddings.shape[0]
            ),

        "dimension":
            int(
                embeddings.shape[1]
            ),

        "metadata_records":
            len(
                metadata
            ),
    }

    with INDEX_INFO_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            info,
            file,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "BUILD FAISS INDEX"
    )
    print("=" * 100)

    embeddings = (
        load_embeddings()
    )

    metadata = (
        load_metadata()
    )

    validate_inputs(
        embeddings,
        metadata
    )

    index = (
        build_index(
            embeddings
        )
    )

    validate_index(
        index,
        embeddings
    )

    save_index(
        index,
        embeddings,
        metadata
    )

    print()

    print(
        "FAISS index saved to:"
    )

    print(
        INDEX_PATH
    )

    print()

    print(
        "Index info saved to:"
    )

    print(
        INDEX_INFO_PATH
    )

    print()

    print(
        "STATUS: FAISS BUILD PASSED"
    )


if __name__ == "__main__":
    main()