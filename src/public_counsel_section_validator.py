from pathlib import Path
from collections import defaultdict

from public_counsel_toc_extractor import (
    extract_toc,
)

from public_counsel_section_extractor import (
    parse_trusted_pages,
    build_document_lines,
    locate_toc_sections,
    build_sections,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# HELPERS
# ============================================================

def normalize(text: str) -> str:
    return " ".join(
        text.strip().split()
    )


def get_parent_id(section_id: str):
    """
    Examples:

    I.A      -> I
    V.B.1    -> V.B
    VI.H.3   -> VI.H
    I        -> None
    """

    parts = section_id.split(".")

    if len(parts) == 1:
        return None

    return ".".join(
        parts[:-1]
    )


def get_direct_children(
    section,
    sections
):
    """
    Return direct children only.

    Example:

    V.B
    ├── V.B.1
    ├── V.B.2
    └── V.B.3
    """

    parent_id = section[
        "section_id"
    ]

    parent_parts = (
        parent_id.split(".")
    )

    children = []

    for candidate in sections:

        child_id = candidate[
            "section_id"
        ]

        child_parts = (
            child_id.split(".")
        )

        if (
            len(child_parts)
            != len(parent_parts) + 1
        ):
            continue

        if get_parent_id(
            child_id
        ) == parent_id:

            children.append(
                candidate
            )

    return children


def text_signature(
    text: str
) -> str:

    return normalize(
        text
    ).lower()


# ============================================================
# LOAD PUBLIC COUNSEL SECTIONS
# ============================================================

def load_sections():

    toc_sections = (
        extract_toc()
    )

    pages = (
        parse_trusted_pages()
    )

    document_lines = (
        build_document_lines(
            pages
        )
    )

    located_sections = (
        locate_toc_sections(
            document_lines,
            toc_sections
        )
    )

    sections = (
        build_sections(
            document_lines,
            located_sections
        )
    )

    return (
        toc_sections,
        located_sections,
        sections,
    )


# ============================================================
# HIERARCHY VALIDATION
# ============================================================

def validate_hierarchy(
    sections
):

    problems = []

    section_ids = {
        section["section_id"]
        for section
        in sections
    }

    for section in sections:

        section_id = section[
            "section_id"
        ]

        parent_id = get_parent_id(
            section_id
        )

        if parent_id is None:
            continue

        if parent_id not in section_ids:

            problems.append({
                "section_id":
                    section_id,

                "problem":
                    f"Missing parent "
                    f"{parent_id}",
            })

    return problems


# ============================================================
# EMPTY SECTION VALIDATION
# ============================================================

def validate_empty_sections(
    sections
):
    """
    Empty Parent:
        valid if section has children.

    Empty Leaf:
        suspicious and needs review.
    """

    empty_parents = []
    empty_leafs = []

    for section in sections:

        text = section[
            "text"
        ].strip()

        if text:
            continue

        children = (
            get_direct_children(
                section,
                sections
            )
        )

        if children:

            empty_parents.append({
                "section_id":
                    section[
                        "section_id"
                    ],

                "title":
                    section[
                        "title"
                    ],

                "children": [
                    child[
                        "section_id"
                    ]
                    for child
                    in children
                ],
            })

        else:

            empty_leafs.append({
                "section_id":
                    section[
                        "section_id"
                    ],

                "title":
                    section[
                        "title"
                    ],

                "page_start":
                    section[
                        "page_start"
                    ],

                "page_end":
                    section[
                        "page_end"
                    ],
            })

    return (
        empty_parents,
        empty_leafs,
    )


# ============================================================
# DUPLICATE VALIDATION
# ============================================================

def validate_duplicates(
    sections
):

    signature_map = (
        defaultdict(list)
    )

    for section in sections:

        text = section[
            "text"
        ].strip()

        if not text:
            continue

        signature = (
            text_signature(
                text
            )
        )

        # Ignore tiny generic text
        if len(signature) < 100:
            continue

        signature_map[
            signature
        ].append(
            section[
                "section_id"
            ]
        )

    duplicates = []

    for (
        signature,
        section_ids
    ) in signature_map.items():

        if len(section_ids) > 1:

            duplicates.append({
                "sections":
                    section_ids,

                "text_length":
                    len(signature),
            })

    return duplicates


# ============================================================
# SIZE STATS
# ============================================================

def calculate_size_stats(
    sections
):

    stats = []

    for section in sections:

        text = section[
            "text"
        ]

        chars = len(
            text
        )

        words = len(
            text.split()
        )

        stats.append({
            "section_id":
                section[
                    "section_id"
                ],

            "title":
                section[
                    "title"
                ],

            "chars":
                chars,

            "words":
                words,
        })

    return stats


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("=" * 100)
    print(
        "PUBLIC COUNSEL SECTION VALIDATOR"
    )
    print("=" * 100)

    (
        toc_sections,
        located_sections,
        sections,
    ) = load_sections()

    missing_alignment = (
        len(toc_sections)
        - len(located_sections)
    )

    hierarchy_problems = (
        validate_hierarchy(
            sections
        )
    )

    (
        empty_parents,
        empty_leafs,
    ) = validate_empty_sections(
        sections
    )

    duplicates = (
        validate_duplicates(
            sections
        )
    )

    size_stats = (
        calculate_size_stats(
            sections
        )
    )

    largest_sections = sorted(
        size_stats,
        key=lambda item:
            item["chars"],
        reverse=True
    )[:10]

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        f"TOC sections          : "
        f"{len(toc_sections)}"
    )

    print(
        f"Aligned sections      : "
        f"{len(located_sections)}"
    )

    print(
        f"Sections extracted    : "
        f"{len(sections)}"
    )

    print(
        f"Missing alignments    : "
        f"{missing_alignment}"
    )

    print(
        f"Empty parent sections : "
        f"{len(empty_parents)}"
    )

    print(
        f"Empty leaf sections   : "
        f"{len(empty_leafs)}"
    )

    print(
        f"Hierarchy problems    : "
        f"{len(hierarchy_problems)}"
    )

    print(
        f"Duplicate texts       : "
        f"{len(duplicates)}"
    )

    print()

    # ========================================================
    # EMPTY PARENTS
    # ========================================================

    if empty_parents:

        print(
            "EMPTY PARENT SECTIONS"
        )

        print("-" * 100)

        for item in empty_parents:

            print(
                f"{item['section_id']} | "
                f"{item['title']} | "
                f"children="
                f"{item['children']}"
            )

        print()

    # ========================================================
    # EMPTY LEAFS
    # ========================================================

    if empty_leafs:

        print(
            "EMPTY LEAF SECTIONS"
        )

        print("-" * 100)

        for item in empty_leafs:

            print(
                f"{item['section_id']} | "
                f"{item['title']} | "
                f"pages="
                f"{item['page_start']}"
                f"-"
                f"{item['page_end']}"
            )

        print()

    # ========================================================
    # HIERARCHY PROBLEMS
    # ========================================================

    if hierarchy_problems:

        print(
            "HIERARCHY PROBLEMS"
        )

        print("-" * 100)

        for item in hierarchy_problems:

            print(
                f"{item['section_id']} | "
                f"{item['problem']}"
            )

        print()

    # ========================================================
    # DUPLICATES
    # ========================================================

    if duplicates:

        print(
            "DUPLICATE CONTENT"
        )

        print("-" * 100)

        for item in duplicates:

            print(
                f"{item['sections']} | "
                f"length="
                f"{item['text_length']}"
            )

        print()

    # ========================================================
    # LARGEST SECTIONS
    # ========================================================

    print(
        "LARGEST SECTIONS"
    )

    print("-" * 100)

    for item in largest_sections:

        print(
            f"{item['section_id']:<10} | "
            f"{item['chars']:>6} chars | "
            f"{item['words']:>5} words | "
            f"{item['title']}"
        )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    passed = (
        missing_alignment == 0
        and len(
            empty_leafs
        ) == 0
        and len(
            hierarchy_problems
        ) == 0
        and len(
            duplicates
        ) == 0
    )

    print()

    if passed:

        print(
            "STATUS: PUBLIC COUNSEL "
            "SECTION VALIDATION PASSED"
        )

    else:

        print(
            "STATUS: PUBLIC COUNSEL "
            "SECTION VALIDATION "
            "NEEDS REVIEW"
        )


if __name__ == "__main__":
    main()