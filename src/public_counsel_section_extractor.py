from pathlib import Path
import re

from public_counsel_toc_extractor import (
    extract_toc,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"

TRUSTED_PATH = (
    TRUSTED_DIR
    / "public_counsel_employee_handbook.txt"
)


# ============================================================
# HELPERS
# ============================================================

def normalize(text: str) -> str:
    """
    Normalize whitespace and punctuation noise.
    """

    text = text.replace("…", " ")

    text = re.sub(
        r"\.{3,}",
        " ",
        text
    )

    text = " ".join(
        text.strip().split()
    )

    return text.strip()


def normalize_title(text: str) -> str:
    """
    Normalize section titles for comparison.

    Removes:
    - whitespace noise
    - TOC dot leaders
    - footnote roman numerals
    - trailing punctuation noise
    """

    text = normalize(text)

    # Remove trailing footnote roman numerals
    # Example:
    # Harassmentiii -> Harassment
    text = re.sub(
        r"[ivxlcdm]+$",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    # Remove trailing punctuation noise
    # Examples:
    # "Substitution of Paid Leave ."
    # -> "Substitution of Paid Leave"
    #
    # "Workplace Violence Prevention ."
    # -> "Workplace Violence Prevention"
    text = re.sub(
        r"[\s\.\,\;:]+$",
        "",
        text
    ).strip()

    return text

# ============================================================
# READ TRUSTED TEXT PAGE BY PAGE
# ============================================================

PAGE_PATTERN = re.compile(
    r"===== PAGE (\d+) ====="
)


def parse_trusted_pages():

    text = TRUSTED_PATH.read_text(
        encoding="utf-8"
    )

    matches = list(
        PAGE_PATTERN.finditer(text)
    )

    pages = {}

    for index, match in enumerate(
        matches
    ):

        page_number = int(
            match.group(1)
        )

        start = match.end()

        if index + 1 < len(matches):

            end = matches[
                index + 1
            ].start()

        else:

            end = len(text)

        page_text = (
            text[start:end]
            .strip()
        )

        pages[
            page_number
        ] = page_text

    return pages


# ============================================================
# BUILD ORDERED DOCUMENT LINES
# ============================================================

def build_document_lines(
    pages
):

    document_lines = []

    for page_number in sorted(
        pages.keys()
    ):

        lines = (
            pages[
                page_number
            ]
            .splitlines()
        )

        for line in lines:

            cleaned = normalize(
                line
            )

            if not cleaned:
                continue

            document_lines.append({
                "page":
                    page_number,

                "text":
                    cleaned,
            })

    return document_lines


# ============================================================
# MATCHING
# ============================================================

def title_matches(
    line_text: str,
    title: str
) -> bool:
    """
    Compare trusted text line with TOC title.

    We allow slight formatting differences.
    """

    line_normalized = (
        normalize_title(
            line_text
        ).lower()
    )

    title_normalized = (
        normalize_title(
            title
        ).lower()
    )

    if not line_normalized:
        return False

    if not title_normalized:
        return False

    # Exact
    if (
        line_normalized
        == title_normalized
    ):
        return True

    # Trusted text may contain prefix:
    # A. Employment At-Will
    #
    # while TOC gives:
    # Employment At-Will

    if line_normalized.endswith(
        title_normalized
    ):
        return True

    return False


# ============================================================
# LOCATE SECTIONS
# ============================================================

def locate_toc_sections(
    document_lines,
    toc_sections
):
    """
    Locate every TOC section heading
    inside trusted text.
    """

    located = []

    search_start = 0

    for section in toc_sections:

        title = section[
            "title"
        ]

        page_hint = section[
            "page_hint"
        ]

        found_index = None

        # --------------------------------------------
        # Prefer search near TOC page hint
        # --------------------------------------------

        candidate_indexes = []

        for index in range(
            search_start,
            len(document_lines)
        ):

            line = document_lines[
                index
            ]

            # +/- 2 pages around hint
            if abs(
                line["page"]
                - page_hint
            ) <= 2:

                candidate_indexes.append(
                    index
                )

        # First search near page hint
        for index in candidate_indexes:

            line = document_lines[
                index
            ]

            if title_matches(
                line["text"],
                title
            ):

                found_index = index
                break

        # --------------------------------------------
        # Fallback: global forward search
        # --------------------------------------------

        if found_index is None:

            for index in range(
                search_start,
                len(document_lines)
            ):

                line = document_lines[
                    index
                ]

                if title_matches(
                    line["text"],
                    title
                ):

                    found_index = index
                    break

        if found_index is None:

            print(
                "WARNING: Section heading "
                "not found in trusted text:"
            )

            print(
                f"  {section['section_id']} "
                f"| {title}"
            )

            continue

        located.append({
            **section,
            "line_index":
                found_index,

            "actual_page":
                document_lines[
                    found_index
                ]["page"],

            "matched_line":
                document_lines[
                    found_index
                ]["text"],
        })

        search_start = (
            found_index + 1
        )

    return located


# ============================================================
# EXTRACT CONTENT BETWEEN HEADINGS
# ============================================================

def build_sections(
    document_lines,
    located_sections
):

    sections = []

    for index, section in enumerate(
        located_sections
    ):

        start = (
            section[
                "line_index"
            ]
            + 1
        )

        if (
            index + 1
            < len(
                located_sections
            )
        ):

            end = located_sections[
                index + 1
            ]["line_index"]

        else:

            end = len(
                document_lines
            )

        content_lines = (
            document_lines[
                start:end
            ]
        )

        text = "\n".join(
            line["text"]
            for line
            in content_lines
        ).strip()

        pages = [
            line["page"]
            for line
            in content_lines
        ]

        if pages:

            page_start = min(
                pages
            )

            page_end = max(
                pages
            )

        else:

            page_start = (
                section[
                    "actual_page"
                ]
            )

            page_end = (
                section[
                    "actual_page"
                ]
            )

        sections.append({
            "section_id":
                section[
                    "section_id"
                ],

            "title":
                section[
                    "title"
                ],

            "level":
                section[
                    "level"
                ],

            "page_hint":
                section[
                    "page_hint"
                ],

            "page_start":
                page_start,

            "page_end":
                page_end,

            "text":
                text,
        })

    return sections


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "PUBLIC COUNSEL SECTION EXTRACTOR"
    )
    print("=" * 100)

    toc_sections = (
        extract_toc()
    )

    print(
        f"TOC sections found     : "
        f"{len(toc_sections)}"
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

    print(
        f"Sections aligned       : "
        f"{len(located_sections)}"
    )

    print(
        f"Sections extracted     : "
        f"{len(sections)}"
    )

    print()

    print(
        "SAMPLE SECTIONS"
    )

    print("-" * 100)

    for section in sections[:10]:

        print(
            f"{section['section_id']:<10} | "
            f"Level {section['level']} | "
            f"Pages "
            f"{section['page_start']}"
            f"-"
            f"{section['page_end']} | "
            f"{section['title']}"
        )

        print(
            f"Text length: "
            f"{len(section['text'])}"
        )

        print()

        print(
            section[
                "text"
            ][:400]
        )

        print()

        print("-" * 100)

    print()

    if (
        len(toc_sections)
        == len(located_sections)
        == len(sections)
    ):

        print(
            "STATUS: PUBLIC COUNSEL "
            "SECTION EXTRACTION PASSED"
        )

    else:

        print(
            "STATUS: PUBLIC COUNSEL "
            "SECTION EXTRACTION NEEDS REVIEW"
        )


if __name__ == "__main__":
    main()