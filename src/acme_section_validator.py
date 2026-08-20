from pathlib import Path
import csv
from collections import defaultdict

from acme_section_extractor import (
    extract_pdf_headings,
    parse_trusted_pages,
    build_document_lines,
    locate_headings,
    build_sections,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "data_quality_report_final.csv"
)

PUBLIC_COUNSEL_FILE = "public_counsel_employee_handbook.pdf"


# ============================================================
# BASIC HELPERS
# ============================================================

def normalize(text: str) -> str:
    """
    Normalize whitespace for reliable comparison.
    """
    return " ".join(
        text.strip().split()
    )


def is_child_section(
    parent_id: str,
    child_id: str
) -> bool:
    """
    Examples:

    3 -> 3.1       True
    3 -> 3.1.1     True
    3.1 -> 3.1.1   True
    3 -> 4.1       False
    """

    return child_id.startswith(
        parent_id + "."
    )


def get_direct_children(
    section,
    sections
):
    """
    Return only direct children.

    Example:

    3
    ├── 3.1      direct child
    ├── 3.2      direct child
    └── 3.1.1    NOT direct child of 3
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

        if not is_child_section(
            parent_id,
            child_id
        ):
            continue

        child_parts = (
            child_id.split(".")
        )

        if (
            len(child_parts)
            == len(parent_parts) + 1
        ):
            children.append(
                candidate
            )

    return children


def text_signature(
    text: str
) -> str:
    """
    Create normalized signature
    for duplicate comparison.
    """

    return normalize(
        text
    ).lower()


# ============================================================
# LOAD PREVIOUS DATA QUALITY DECISIONS
# ============================================================

def load_excluded_table_pages():
    """
    Read previous Data Quality decisions and collect
    pages containing tables intentionally excluded
    from the trusted dataset.

    Expected CSV columns:
        filename
        page
        content_type
        final_action

    Returns example:

    {
        "acceptable-use-policy.pdf": {6},
        "benefits-overview.pdf": {1, 7},
        ...
    }
    """

    excluded_pages = defaultdict(set)

    if not REPORT_PATH.exists():

        raise FileNotFoundError(
            f"Quality report not found: "
            f"{REPORT_PATH}"
        )

    with REPORT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        # ----------------------------------------------------
        # Validate required CSV columns
        # ----------------------------------------------------

        required_columns = {
            "filename",
            "page",
            "content_type",
            "final_action",
        }

        actual_columns = set(
            reader.fieldnames or []
        )

        missing_columns = (
            required_columns
            - actual_columns
        )

        if missing_columns:

            raise ValueError(
                "Missing required columns "
                f"in quality report: "
                f"{sorted(missing_columns)}"
            )

        # ----------------------------------------------------
        # Read Data Quality decisions
        # ----------------------------------------------------

        for row in reader:

            filename = (
                row["filename"]
                .strip()
            )

            content_type = (
                row["content_type"]
                .strip()
                .lower()
            )

            final_action = (
                row["final_action"]
                .strip()
                .upper()
            )

            page_value = (
                row["page"]
                .strip()
            )

            # We only care about tables that were
            # intentionally excluded.
            if content_type != "table":
                continue

            if final_action != "EXCLUDE_TABLE":
                continue

            if not filename:
                continue

            if not page_value:
                continue

            try:

                page = int(
                    float(
                        page_value
                    )
                )

            except ValueError:

                continue

            excluded_pages[
                filename
            ].add(
                page
            )

    return excluded_pages

# ============================================================
# HIERARCHY VALIDATION
# ============================================================

def validate_hierarchy(
    sections
):

    problems = []

    section_ids = {
        section[
            "section_id"
        ]
        for section
        in sections
    }

    for section in sections:

        section_id = section[
            "section_id"
        ]

        parts = (
            section_id.split(".")
        )

        # Main section
        # Example: 3
        if len(parts) == 1:
            continue

        parent_id = ".".join(
            parts[:-1]
        )

        if (
            parent_id
            not in section_ids
        ):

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
    sections,
    excluded_pages
):
    """
    Classify empty sections into:

    1. Empty parent
       Valid because it has child sections.

    2. Expected empty leaf
       Empty because its table was intentionally
       excluded during Data Quality processing.

    3. Unexpected empty leaf
       Empty without a known reason.
    """

    empty_parents = []
    expected_empty = []
    unexpected_empty = []

    for section in sections:

        text = section[
            "text"
        ].strip()

        # Section contains content
        if text:
            continue

        children = (
            get_direct_children(
                section,
                sections
            )
        )

        # ----------------------------------------------------
        # EMPTY PARENT
        # ----------------------------------------------------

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

            continue

        # ----------------------------------------------------
        # EMPTY LEAF
        # ----------------------------------------------------

        page_start = section[
            "page_start"
        ]

        page_end = section[
            "page_end"
        ]

        section_pages = set(
            range(
                page_start,
                page_end + 1
            )
        )

        related_excluded_pages = (
            section_pages
            & excluded_pages
        )

        # Known Data Quality reason
        if related_excluded_pages:

            expected_empty.append({
                "section_id":
                    section[
                        "section_id"
                    ],

                "title":
                    section[
                        "title"
                    ],

                "pages":
                    sorted(
                        related_excluded_pages
                    ),

                "reason":
                    (
                        "Excluded unreliable "
                        "table"
                    ),
            })

        else:

            unexpected_empty.append({
                "section_id":
                    section[
                        "section_id"
                    ],

                "title":
                    section[
                        "title"
                    ],

                "page_start":
                    page_start,

                "page_end":
                    page_end,
            })

    return (
        empty_parents,
        expected_empty,
        unexpected_empty,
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

        # Ignore tiny generic content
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
# SIZE STATISTICS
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
# LOAD SECTIONS FOR ONE DOCUMENT
# ============================================================

def load_sections(
    pdf_path: Path
):

    trusted_path = (
        TRUSTED_DIR
        / (
            pdf_path.stem
            + ".txt"
        )
    )

    if not trusted_path.exists():

        raise FileNotFoundError(
            f"Trusted file not found: "
            f"{trusted_path}"
        )

    pdf_headings = (
        extract_pdf_headings(
            pdf_path
        )
    )

    pages = (
        parse_trusted_pages(
            trusted_path
        )
    )

    document_lines = (
        build_document_lines(
            pages
        )
    )

    located_headings = (
        locate_headings(
            document_lines,
            pdf_headings
        )
    )

    sections = (
        build_sections(
            document_lines,
            located_headings
        )
    )

    return (
        pdf_headings,
        located_headings,
        sections,
    )


# ============================================================
# VALIDATE ONE DOCUMENT
# ============================================================

def validate_document(
    pdf_path: Path,
    excluded_table_pages
):

    (
        pdf_headings,
        located_headings,
        sections,
    ) = load_sections(
        pdf_path
    )

    # --------------------------------------------------------
    # Get previously excluded table pages
    # --------------------------------------------------------

    excluded_pages = (
        excluded_table_pages.get(
            pdf_path.name,
            set()
        )
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    hierarchy_problems = (
        validate_hierarchy(
            sections
        )
    )

    (
        empty_parents,
        expected_empty,
        unexpected_empty
    ) = validate_empty_sections(
        sections,
        excluded_pages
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
            item[
                "chars"
            ],
        reverse=True
    )[:5]

    missing_alignment = (
        len(pdf_headings)
        - len(located_headings)
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print()
    print("=" * 100)
    print(
        f"FILE: "
        f"{pdf_path.name}"
    )
    print("=" * 100)

    print(
        f"PDF headings          : "
        f"{len(pdf_headings)}"
    )

    print(
        f"Aligned headings      : "
        f"{len(located_headings)}"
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
        f"Expected empty leaves : "
        f"{len(expected_empty)}"
    )

    print(
        f"Unexpected empty      : "
        f"{len(unexpected_empty)}"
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
    # EXPECTED EMPTY
    # ========================================================

    if expected_empty:

        print(
            "EXPECTED EMPTY "
            "LEAF SECTIONS"
        )

        print("-" * 100)

        for item in expected_empty:

            print(
                f"{item['section_id']} | "
                f"{item['title']} | "
                f"pages="
                f"{item['pages']} | "
                f"{item['reason']}"
            )

        print()

    # ========================================================
    # UNEXPECTED EMPTY
    # ========================================================

    if unexpected_empty:

        print(
            "UNEXPECTED EMPTY "
            "LEAF SECTIONS"
        )

        print("-" * 100)

        for item in unexpected_empty:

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
    # SIZE INFORMATION
    # ========================================================

    print(
        "LARGEST SECTIONS"
    )

    print("-" * 100)

    for item in largest_sections:

        print(
            f"{item['section_id']:<8} | "
            f"{item['chars']:>5} chars | "
            f"{item['words']:>4} words | "
            f"{item['title']}"
        )

    # ========================================================
    # FINAL STATUS
    # ========================================================

    passed = (
        missing_alignment == 0
        and len(
            unexpected_empty
        ) == 0
        and len(
            hierarchy_problems
        ) == 0
        and len(
            duplicates
        ) == 0
    )

    if passed:

        status = "PASS"

    else:

        status = "REVIEW"

    print()
    print(
        f"STATUS: {status}"
    )

    return {
        "status":
            status,

        "sections":
            len(sections),

        "empty_parents":
            len(
                empty_parents
            ),

        "expected_empty":
            len(
                expected_empty
            ),

        "unexpected_empty":
            len(
                unexpected_empty
            ),

        "hierarchy_problems":
            len(
                hierarchy_problems
            ),

        "duplicates":
            len(
                duplicates
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "ACME SECTION VALIDATOR"
    )
    print("=" * 100)

    # --------------------------------------------------------
    # Load Data Quality lineage
    # --------------------------------------------------------

    excluded_table_pages = (
        load_excluded_table_pages()
    )

    print(
        f"Documents with excluded "
        f"table pages: "
        f"{len(excluded_table_pages)}"
    )

    # --------------------------------------------------------
    # Load Acme PDFs
    # --------------------------------------------------------

    pdf_files = sorted(
        RAW_DIR.glob(
            "*.pdf"
        )
    )

    acme_files = [
        pdf
        for pdf
        in pdf_files
        if pdf.name
        != PUBLIC_COUNSEL_FILE
    ]

    print(
        f"Acme documents found: "
        f"{len(acme_files)}"
    )

    results = []

    # --------------------------------------------------------
    # Validate every Acme document
    # --------------------------------------------------------

    for pdf_path in acme_files:

        result = (
            validate_document(
                pdf_path,
                excluded_table_pages
            )
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    pass_count = sum(
        result[
            "status"
        ] == "PASS"
        for result
        in results
    )

    review_count = (
        len(results)
        - pass_count
    )

    total_expected_empty = sum(
        result[
            "expected_empty"
        ]
        for result
        in results
    )

    total_unexpected_empty = sum(
        result[
            "unexpected_empty"
        ]
        for result
        in results
    )

    print()
    print("=" * 100)
    print(
        "FINAL SECTION VALIDATION"
    )
    print("=" * 100)

    print(
        f"Documents checked      : "
        f"{len(results)}"
    )

    print(
        f"PASS                   : "
        f"{pass_count}"
    )

    print(
        f"REVIEW                 : "
        f"{review_count}"
    )

    print(
        f"Expected empty sections: "
        f"{total_expected_empty}"
    )

    print(
        f"Unexpected empty       : "
        f"{total_unexpected_empty}"
    )

    if review_count == 0:

        print()
        print(
            "STATUS: ACME SECTION "
            "VALIDATION PASSED"
        )

    else:

        print()
        print(
            "STATUS: SECTION "
            "VALIDATION NEEDS REVIEW"
        )


if __name__ == "__main__":
    main()