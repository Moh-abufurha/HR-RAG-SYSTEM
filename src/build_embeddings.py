from pathlib import Path
import json
import numpy as np

from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunks_final.jsonl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
)

EMBEDDINGS_PATH = (
    OUTPUT_DIR
    / "embeddings.npy"
)

METADATA_PATH = (
    OUTPUT_DIR
    / "metadata.jsonl"
)


MODEL_NAME = "BAAI/bge-small-en-v1.5"


# ============================================================
# LOAD FINAL CHUNKS
# ============================================================

def load_chunks():

    if not CHUNKS_PATH.exists():

        raise FileNotFoundError(
            f"Chunks file not found: "
            f"{CHUNKS_PATH}"
        )

    chunks = []

    with CHUNKS_PATH.open(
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

                chunk = json.loads(
                    line
                )

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON on line "
                    f"{line_number}: "
                    f"{error}"
                )

            chunks.append(
                chunk
            )

    return chunks


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print(
        f"Loading embedding model:"
    )

    print(
        MODEL_NAME
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    return model


# ============================================================
# BUILD EMBEDDINGS
# ============================================================

def build_embeddings(
    model,
    chunks
):

    texts = [
        chunk["text"]
        for chunk
        in chunks
    ]

    print()

    print(
        f"Generating embeddings "
        f"for {len(texts)} chunks..."
    )

    embeddings = model.encode(
        texts,

        batch_size=32,

        show_progress_bar=True,

        normalize_embeddings=True,

        convert_to_numpy=True,
    )

    embeddings = embeddings.astype(
        "float32"
    )

    return embeddings


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

def save_embeddings(
    embeddings
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_PATH,
        embeddings
    )


# ============================================================
# SAVE METADATA
# ============================================================

def save_metadata(
    chunks
):

    with METADATA_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:

            metadata = {
                "chunk_id":
                    chunk[
                        "chunk_id"
                    ],

                "source":
                    chunk[
                        "source"
                    ],

                "section_id":
                    chunk[
                        "section_id"
                    ],

                "section_title":
                    chunk[
                        "section_title"
                    ],

                "section_level":
                    chunk[
                        "section_level"
                    ],

                "page_start":
                    chunk[
                        "page_start"
                    ],

                "page_end":
                    chunk[
                        "page_end"
                    ],

                "chunk_index":
                    chunk[
                        "chunk_index"
                    ],

                "chunks_in_section":
                    chunk[
                        "chunks_in_section"
                    ],

                "word_count":
                    chunk[
                        "word_count"
                    ],

                "text":
                    chunk[
                        "text"
                    ],
            }

            file.write(
                json.dumps(
                    metadata,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )


# ============================================================
# VALIDATION
# ============================================================

def validate_embeddings(
    embeddings,
    chunks,
    model
):

    print()
    print("=" * 100)
    print(
        "EMBEDDING VALIDATION"
    )
    print("=" * 100)

    expected_chunks = len(
        chunks
    )

    expected_dimension = (
        model.get_sentence_embedding_dimension()
    )

    print(
        f"Chunks              : "
        f"{expected_chunks}"
    )

    print(
        f"Embedding rows      : "
        f"{embeddings.shape[0]}"
    )

    print(
        f"Embedding dimension : "
        f"{embeddings.shape[1]}"
    )

    print(
        f"Expected dimension  : "
        f"{expected_dimension}"
    )

    print(
        f"Data type           : "
        f"{embeddings.dtype}"
    )

    # --------------------------------------------------------
    # Count check
    # --------------------------------------------------------

    if (
        embeddings.shape[0]
        != expected_chunks
    ):

        raise ValueError(
            "Embedding count does not "
            "match chunk count."
        )

    # --------------------------------------------------------
    # Dimension check
    # --------------------------------------------------------

    if (
        embeddings.shape[1]
        != expected_dimension
    ):

        raise ValueError(
            "Embedding dimension mismatch."
        )

    # --------------------------------------------------------
    # NaN / Inf check
    # --------------------------------------------------------

    if np.isnan(
        embeddings
    ).any():

        raise ValueError(
            "NaN values detected "
            "in embeddings."
        )

    if np.isinf(
        embeddings
    ).any():

        raise ValueError(
            "Infinite values detected "
            "in embeddings."
        )

    # --------------------------------------------------------
    # Normalization check
    # --------------------------------------------------------

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    avg_norm = float(
        norms.mean()
    )

    min_norm = float(
        norms.min()
    )

    max_norm = float(
        norms.max()
    )

    print()

    print(
        f"Average vector norm : "
        f"{avg_norm:.6f}"
    )

    print(
        f"Min vector norm     : "
        f"{min_norm:.6f}"
    )

    print(
        f"Max vector norm     : "
        f"{max_norm:.6f}"
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-3
    ):

        raise ValueError(
            "Embeddings are not "
            "properly normalized."
        )

    print()

    print(
        "STATUS: EMBEDDING "
        "VALIDATION PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "BUILD EMBEDDINGS"
    )
    print("=" * 100)

    chunks = (
        load_chunks()
    )

    print(
        f"Final chunks loaded: "
        f"{len(chunks)}"
    )

    model = (
        load_model()
    )

    embeddings = (
        build_embeddings(
            model,
            chunks
        )
    )

    validate_embeddings(
        embeddings,
        chunks,
        model
    )

    save_embeddings(
        embeddings
    )

    save_metadata(
        chunks
    )

    print()

    print(
        "Embeddings saved to:"
    )

    print(
        EMBEDDINGS_PATH
    )

    print()

    print(
        "Metadata saved to:"
    )

    print(
        METADATA_PATH
    )


if __name__ == "__main__":
    main()