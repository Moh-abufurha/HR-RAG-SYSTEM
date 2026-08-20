from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunks.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunks_final.jsonl"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunk_filter_report.json"
)


# ============================================================
# EXCLUSION DECISIONS
# ============================================================

EXCLUDED_CHUNKS = {
    "information-security-policy__10.1__1": {
        "reason": (
            "Incomplete standalone content. "
            "The section is only an introduction "
            "to an excluded unreliable table."
        )
    },

    "acceptable-use-policy__9.1__1": {
        "reason": (
            "Incomplete standalone content. "
            "The section is only an introduction "
            "to an excluded unreliable table."
        )
    },

    "public_counsel_employee_handbook__I.A__1": {
        "reason": (
            "Low-value template content containing "
            "placeholders instead of real HR policy information."
        )
    },
}


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {INPUT_PATH}"
        )

    chunks = []

    with INPUT_PATH.open(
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
                    f"{line_number}: {error}"
                )

            chunks.append(
                chunk
            )

    return chunks


# ============================================================
# FILTER
# ============================================================

def filter_chunks(
    chunks
):

    kept = []
    excluded = []

    for chunk in chunks:

        chunk_id = chunk[
            "chunk_id"
        ]

        if (
            chunk_id
            in EXCLUDED_CHUNKS
        ):

            decision = (
                EXCLUDED_CHUNKS[
                    chunk_id
                ]
            )

            excluded.append({
                "chunk_id":
                    chunk_id,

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

                "word_count":
                    chunk[
                        "word_count"
                    ],

                "reason":
                    decision[
                        "reason"
                    ],
            })

            continue

        kept.append(
            chunk
        )

    return (
        kept,
        excluded
    )


# ============================================================
# SAVE FINAL CHUNKS
# ============================================================

def save_final_chunks(
    chunks
):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )


# ============================================================
# SAVE FILTER REPORT
# ============================================================

def save_report(
    original_count,
    kept,
    excluded
):

    report = {
        "original_chunks":
            original_count,

        "final_chunks":
            len(
                kept
            ),

        "excluded_chunks":
            len(
                excluded
            ),

        "excluded_details":
            excluded,
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_final_chunks(
    chunks
):

    problems = []

    chunk_ids = set()

    for chunk in chunks:

        chunk_id = chunk.get(
            "chunk_id"
        )

        text = (
            chunk.get(
                "text",
                ""
            )
            .strip()
        )

        if not chunk_id:

            problems.append(
                "Chunk missing chunk_id"
            )

            continue

        if chunk_id in chunk_ids:

            problems.append(
                f"Duplicate chunk_id: "
                f"{chunk_id}"
            )

        chunk_ids.add(
            chunk_id
        )

        if not text:

            problems.append(
                f"Empty text: "
                f"{chunk_id}"
            )

        word_count = chunk.get(
            "word_count",
            0
        )

        if word_count > 800:

            problems.append(
                f"Oversized chunk: "
                f"{chunk_id} "
                f"({word_count} words)"
            )

    return problems


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "FINAL CHUNK FILTER"
    )
    print("=" * 100)

    chunks = (
        load_chunks()
    )

    print(
        f"Original chunks : "
        f"{len(chunks)}"
    )

    (
        kept,
        excluded
    ) = filter_chunks(
        chunks
    )

    print(
        f"Excluded chunks : "
        f"{len(excluded)}"
    )

    print(
        f"Final chunks    : "
        f"{len(kept)}"
    )

    print()

    if excluded:

        print(
            "EXCLUDED CHUNKS"
        )

        print("-" * 100)

        for item in excluded:

            print(
                f"{item['chunk_id']}"
            )

            print(
                f"  Source : "
                f"{item['source']}"
            )

            print(
                f"  Section: "
                f"{item['section_id']} | "
                f"{item['section_title']}"
            )

            print(
                f"  Words  : "
                f"{item['word_count']}"
            )

            print(
                f"  Reason : "
                f"{item['reason']}"
            )

            print()

    # --------------------------------------------------------
    # Validate final set
    # --------------------------------------------------------

    problems = (
        validate_final_chunks(
            kept
        )
    )

    if problems:

        print(
            "FINAL VALIDATION PROBLEMS"
        )

        print("-" * 100)

        for problem in problems:

            print(
                problem
            )

        print()

        print(
            "STATUS: FINAL CHUNKS "
            "NEED REVIEW"
        )

        return

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_final_chunks(
        kept
    )

    save_report(
        len(chunks),
        kept,
        excluded
    )

    print(
        "Final chunks saved to:"
    )

    print(
        OUTPUT_PATH
    )

    print()

    print(
        "Filter report saved to:"
    )

    print(
        REPORT_PATH
    )

    print()

    print(
        "STATUS: FINAL CHUNK DATASET PASSED"
    )


if __name__ == "__main__":
    main()