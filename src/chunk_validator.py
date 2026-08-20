from pathlib import Path
import json
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunks.jsonl"
)


MAX_WORDS = 800
SMALL_CHUNK_WORDS = 30


# ============================================================
# LOAD CHUNKS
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
# REQUIRED FIELDS
# ============================================================

def validate_required_fields(
    chunks
):

    required_fields = {
        "chunk_id",
        "source",
        "section_id",
        "section_title",
        "section_level",
        "page_start",
        "page_end",
        "chunk_index",
        "chunks_in_section",
        "word_count",
        "char_count",
        "text",
    }

    problems = []

    for chunk in chunks:

        missing = (
            required_fields
            - set(
                chunk.keys()
            )
        )

        if missing:

            problems.append({
                "chunk_id":
                    chunk.get(
                        "chunk_id",
                        "<missing>"
                    ),

                "missing":
                    sorted(
                        missing
                    ),
            })

    return problems


# ============================================================
# UNIQUE CHUNK IDS
# ============================================================

def validate_chunk_ids(
    chunks
):

    id_map = (
        defaultdict(list)
    )

    for index, chunk in enumerate(
        chunks
    ):

        chunk_id = chunk.get(
            "chunk_id"
        )

        id_map[
            chunk_id
        ].append(
            index
        )

    duplicates = []

    for (
        chunk_id,
        indexes
    ) in id_map.items():

        if (
            chunk_id is not None
            and len(indexes) > 1
        ):

            duplicates.append({
                "chunk_id":
                    chunk_id,

                "count":
                    len(indexes),
            })

    return duplicates


# ============================================================
# EMPTY TEXT
# ============================================================

def validate_empty_text(
    chunks
):

    empty = []

    for chunk in chunks:

        text = (
            chunk.get(
                "text",
                ""
            )
            .strip()
        )

        if not text:

            empty.append(
                chunk.get(
                    "chunk_id"
                )
            )

    return empty


# ============================================================
# SIZE VALIDATION
# ============================================================

def validate_sizes(
    chunks
):

    oversized = []
    small = []

    for chunk in chunks:

        words = chunk.get(
            "word_count",
            0
        )

        if (
            words
            > MAX_WORDS
        ):

            oversized.append({
                "chunk_id":
                    chunk[
                        "chunk_id"
                    ],

                "words":
                    words,
            })

        if (
            0
            < words
            < SMALL_CHUNK_WORDS
        ):

            small.append(
                chunk
            )

    return (
        oversized,
        small
    )


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(
    text: str
):

    return " ".join(
        text.lower().split()
    )


# ============================================================
# DUPLICATE TEXT VALIDATION
# ============================================================

def validate_duplicate_text(
    chunks
):
    """
    Distinguish between:

    1. Same-source duplicate:
       Same text repeated inside the same document.
       This is a real validation problem.

    2. Cross-source duplicate:
       Same text appears in different documents.
       This may be legitimate policy duplication
       and should not automatically fail validation.
    """

    text_map = (
        defaultdict(list)
    )

    for chunk in chunks:

        text = (
            chunk.get(
                "text",
                ""
            )
            .strip()
        )

        if not text:
            continue

        normalized = (
            normalize_text(
                text
            )
        )

        # Ignore tiny generic text
        if len(normalized) < 100:
            continue

        text_map[
            normalized
        ].append({
            "chunk_id":
                chunk[
                    "chunk_id"
                ],

            "source":
                chunk[
                    "source"
                ],
        })

    same_source_duplicates = []
    cross_source_duplicates = []

    for (
        normalized_text,
        items
    ) in text_map.items():

        if len(items) <= 1:
            continue

        sources = {
            item[
                "source"
            ]
            for item
            in items
        }

        record = {
            "items":
                items,

            "char_length":
                len(
                    normalized_text
                ),
        }

        if len(sources) == 1:

            same_source_duplicates.append(
                record
            )

        else:

            cross_source_duplicates.append(
                record
            )

    return (
        same_source_duplicates,
        cross_source_duplicates,
    )


# ============================================================
# CHUNK INDEX CONSISTENCY
# ============================================================

def validate_section_chunk_index(
    chunks
):

    grouped = (
        defaultdict(list)
    )

    for chunk in chunks:

        key = (
            chunk[
                "source"
            ],
            chunk[
                "section_id"
            ],
        )

        grouped[
            key
        ].append(
            chunk
        )

    problems = []

    for (
        source,
        section_id
    ), items in grouped.items():

        items = sorted(
            items,
            key=lambda x:
                x[
                    "chunk_index"
                ]
        )

        expected_total = len(
            items
        )

        expected_indexes = list(
            range(
                1,
                expected_total + 1
            )
        )

        actual_indexes = [
            item[
                "chunk_index"
            ]
            for item
            in items
        ]

        declared_totals = {
            item[
                "chunks_in_section"
            ]
            for item
            in items
        }

        if (
            actual_indexes
            != expected_indexes
            or declared_totals
            != {
                expected_total
            }
        ):

            problems.append({
                "source":
                    source,

                "section_id":
                    section_id,

                "actual_indexes":
                    actual_indexes,

                "declared_totals":
                    sorted(
                        declared_totals
                    ),

                "expected_total":
                    expected_total,
            })

    return problems


# ============================================================
# SMALL CHUNK CLASSIFICATION
# ============================================================

def classify_small_chunks(
    small_chunks
):
    """
    Small chunks are NOT automatically bad.

    We classify them into:

    KEEP_CANDIDATE
    REVIEW

    Review rules are intentionally conservative.
    """

    keep_candidates = []
    review = []

    for chunk in small_chunks:

        text = (
            chunk[
                "text"
            ]
            .strip()
        )

        words = (
            chunk[
                "word_count"
            ]
        )

        has_sentence_end = (
            text.endswith(".")
            or text.endswith("!")
            or text.endswith("?")
        )

        has_colon = (
            ":" in text
        )

        has_number = any(
            char.isdigit()
            for char
            in text
        )

        # Very tiny chunk
        if words < 10:

            review.append({
                **chunk,

                "review_reason":
                    "Very small chunk (<10 words)",
            })

            continue

        # Small but likely standalone
        if (
            has_sentence_end
            or has_colon
            or has_number
        ):

            keep_candidates.append(
                chunk
            )

        else:

            review.append({
                **chunk,

                "review_reason":
                    (
                        "Small chunk without "
                        "strong standalone signal"
                    ),
            })

    return (
        keep_candidates,
        review
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "FINAL CHUNK VALIDATOR"
    )
    print("=" * 100)

    chunks = (
        load_chunks()
    )

    # --------------------------------------------------------
    # Run validations
    # --------------------------------------------------------

    required_field_problems = (
        validate_required_fields(
            chunks
        )
    )

    duplicate_ids = (
        validate_chunk_ids(
            chunks
        )
    )

    empty_text = (
        validate_empty_text(
            chunks
        )
    )

    (
        oversized,
        small_chunks
    ) = validate_sizes(
        chunks
    )

    (
        same_source_duplicates,
        cross_source_duplicates
    ) = validate_duplicate_text(
        chunks
    )

    index_problems = (
        validate_section_chunk_index(
            chunks
        )
    )

    (
        small_keep_candidates,
        small_review
    ) = classify_small_chunks(
        small_chunks
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        f"Total chunks               : "
        f"{len(chunks)}"
    )

    print(
        f"Required field problems    : "
        f"{len(required_field_problems)}"
    )

    print(
        f"Duplicate chunk IDs        : "
        f"{len(duplicate_ids)}"
    )

    print(
        f"Empty chunk texts          : "
        f"{len(empty_text)}"
    )

    print(
        f"Oversized chunks           : "
        f"{len(oversized)}"
    )

    print(
        f"Same-source duplicates     : "
        f"{len(same_source_duplicates)}"
    )

    print(
        f"Cross-source duplicates    : "
        f"{len(cross_source_duplicates)}"
    )

    print(
        f"Chunk index problems       : "
        f"{len(index_problems)}"
    )

    print(
        f"Small chunks               : "
        f"{len(small_chunks)}"
    )

    print(
        f"Small KEEP candidates      : "
        f"{len(small_keep_candidates)}"
    )

    print(
        f"Small chunks for review    : "
        f"{len(small_review)}"
    )

    # ========================================================
    # REQUIRED FIELD PROBLEMS
    # ========================================================

    if required_field_problems:

        print()
        print(
            "REQUIRED FIELD PROBLEMS"
        )
        print("-" * 100)

        for item in required_field_problems:

            print(
                f"{item['chunk_id']} | "
                f"missing="
                f"{item['missing']}"
            )

    # ========================================================
    # DUPLICATE IDS
    # ========================================================

    if duplicate_ids:

        print()
        print(
            "DUPLICATE CHUNK IDS"
        )
        print("-" * 100)

        for item in duplicate_ids:

            print(
                f"{item['chunk_id']} | "
                f"count="
                f"{item['count']}"
            )

    # ========================================================
    # EMPTY TEXT
    # ========================================================

    if empty_text:

        print()
        print(
            "EMPTY CHUNK TEXTS"
        )
        print("-" * 100)

        for chunk_id in empty_text:

            print(
                chunk_id
            )

    # ========================================================
    # OVERSIZED
    # ========================================================

    if oversized:

        print()
        print(
            "OVERSIZED CHUNKS"
        )
        print("-" * 100)

        for item in oversized:

            print(
                f"{item['chunk_id']} | "
                f"{item['words']} words"
            )

    # ========================================================
    # SAME-SOURCE DUPLICATES
    # ========================================================

    if same_source_duplicates:

        print()
        print(
            "SAME-SOURCE DUPLICATE TEXTS"
        )
        print("-" * 100)

        for item in same_source_duplicates:

            chunk_ids = [
                x[
                    "chunk_id"
                ]
                for x
                in item[
                    "items"
                ]
            ]

            print(
                f"Chunks: "
                f"{chunk_ids}"
            )

            print(
                f"Text length: "
                f"{item['char_length']}"
            )

            print()

    # ========================================================
    # CROSS-SOURCE DUPLICATES
    # ========================================================

    if cross_source_duplicates:

        print()
        print(
            "CROSS-SOURCE DUPLICATE TEXTS"
        )
        print("-" * 100)

        for item in cross_source_duplicates:

            chunk_ids = [
                x[
                    "chunk_id"
                ]
                for x
                in item[
                    "items"
                ]
            ]

            sources = [
                x[
                    "source"
                ]
                for x
                in item[
                    "items"
                ]
            ]

            print(
                f"Chunks: "
                f"{chunk_ids}"
            )

            print(
                f"Sources: "
                f"{sources}"
            )

            print(
                f"Text length: "
                f"{item['char_length']}"
            )

            print()

    # ========================================================
    # INDEX PROBLEMS
    # ========================================================

    if index_problems:

        print()
        print(
            "CHUNK INDEX PROBLEMS"
        )
        print("-" * 100)

        for item in index_problems:

            print(
                f"{item['source']} | "
                f"{item['section_id']}"
            )

            print(
                f"Actual indexes: "
                f"{item['actual_indexes']}"
            )

            print(
                f"Declared totals: "
                f"{item['declared_totals']}"
            )

            print(
                f"Expected total: "
                f"{item['expected_total']}"
            )

            print()

    # ========================================================
    # SMALL KEEP CANDIDATES
    # ========================================================

    if small_keep_candidates:

        print()
        print(
            "SMALL KEEP CANDIDATES"
        )
        print("-" * 100)

        for item in sorted(
            small_keep_candidates,
            key=lambda x:
                x[
                    "word_count"
                ]
        )[:30]:

            preview = (
                item[
                    "text"
                ][:180]
                .replace(
                    "\n",
                    " "
                )
            )

            print(
                f"{item['chunk_id']:<60} | "
                f"{item['word_count']:>3} words | "
                f"{item['section_title']}"
            )

            print(
                f"  Text: "
                f"{preview}"
            )

            print()

    # ========================================================
    # SMALL REVIEW
    # ========================================================

    if small_review:

        print()
        print(
            "SMALL CHUNKS NEEDING REVIEW"
        )
        print("-" * 100)

        for item in sorted(
            small_review,
            key=lambda x:
                x[
                    "word_count"
                ]
        ):

            preview = (
                item[
                    "text"
                ][:180]
                .replace(
                    "\n",
                    " "
                )
            )

            print(
                f"{item['chunk_id']:<60} | "
                f"{item['word_count']:>3} words | "
                f"{item['section_title']}"
            )

            print(
                f"  Reason : "
                f"{item['review_reason']}"
            )

            print(
                f"  Text   : "
                f"{preview}"
            )

            print()

    # ========================================================
    # FINAL STATUS
    # ========================================================

    hard_failures = (
        len(
            required_field_problems
        )
        + len(
            duplicate_ids
        )
        + len(
            empty_text
        )
        + len(
            oversized
        )
        + len(
            same_source_duplicates
        )
        + len(
            index_problems
        )
    )

    print("=" * 100)

    if hard_failures > 0:

        print(
            "STATUS: CHUNK VALIDATION FAILED"
        )

    elif small_review:

        print(
            "STATUS: CHUNK VALIDATION "
            "PASSED WITH SMALL-CHUNK REVIEW"
        )

    else:

        print(
            "STATUS: FINAL CHUNK "
            "VALIDATION PASSED"
        )


if __name__ == "__main__":
    main()