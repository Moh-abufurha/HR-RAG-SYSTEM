from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"


PUBLIC_COUNSEL_FILE = "public_counsel_employee_handbook.pdf"


# ============================================================
# Heading patterns
# ============================================================

MAIN_PATTERN = re.compile(
    r"^\d+\.\s+.+$"
)

SUB_PATTERN = re.compile(
    r"^\d+\.\d+\s+.+$"
)


# ============================================================
# Utilities
# ============================================================

def normalize(text: str) -> str:
    """
    Normalize whitespace so text from PDF and trusted TXT
    can be compared reliably.
    """

    return " ".join(
        text.strip().split()
    )


def is_bold(font_name: str) -> bool:

    if not font_name:
        return False

    name = font_name.lower()

    return any(
        keyword in name
        for keyword in [
            "bold",
            "black",
            "semibold",
            "demi",
        ]
    )


# ============================================================
# STEP 1
# Detect headings from the original PDF layout
# ============================================================

def merge_line_spans(line):

    spans = line.get(
        "spans",
        []
    )

    useful = [
        span
        for span in spans
        if span["text"].strip()
    ]

    if not useful:
        return None

    text = "".join(
        span["text"]
        for span in useful
    ).strip()

    avg_size = sum(
        span["size"]
        for span in useful
    ) / len(useful)

    bold_votes = [
        is_bold(
            span["font"]
        )
        for span in useful
    ]

    bold = (
        sum(bold_votes)
        >= max(
            1,
            len(bold_votes) / 2
        )
    )

    return {
        "text": normalize(text),
        "size": avg_size,
        "bold": bold,
    }


def classify_acme_heading(record):

    text = record["text"]
    size = record["size"]
    bold = record["bold"]

    # Subsection:
    # 3.1 General Expectations
    if (
        SUB_PATTERN.match(text)
        and bold
        and size >= 11.5
    ):
        return 2

    # Main section:
    # 3. Professional Conduct
    if (
        MAIN_PATTERN.match(text)
        and bold
        and size >= 13.5
    ):
        return 1

    return None


def extract_pdf_headings(
    pdf_path: Path
):

    document = pymupdf.open(
        pdf_path
    )

    headings = []

    for page_number, page in enumerate(
        document,
        start=1
    ):

        data = page.get_text(
            "dict"
        )

        for block in data["blocks"]:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                record = merge_line_spans(
                    line
                )

                if record is None:
                    continue

                level = (
                    classify_acme_heading(
                        record
                    )
                )

                if level is None:
                    continue

                text = record["text"]

                if level == 1:

                    match = re.match(
                        r"^(\d+)\.\s+(.+)$",
                        text
                    )

                else:

                    match = re.match(
                        r"^(\d+\.\d+)\s+(.+)$",
                        text
                    )

                if not match:
                    continue

                section_id = (
                    match.group(1)
                )

                title = (
                    match.group(2)
                    .strip()
                )

                headings.append({
                    "page": page_number,
                    "level": level,
                    "section_id": section_id,
                    "title": title,
                    "full_heading": text,
                })

    document.close()

    return headings


# ============================================================
# STEP 2
# Read trusted TXT page by page
# ============================================================

PAGE_PATTERN = re.compile(
    r"===== PAGE (\d+) ====="
)


def parse_trusted_pages(
    txt_path: Path
):

    text = txt_path.read_text(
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
# STEP 3
# Convert trusted text into ordered lines
# ============================================================

def build_document_lines(
    pages
):

    document_lines = []

    for page_number in sorted(
        pages.keys()
    ):

        lines = (
            pages[page_number]
            .splitlines()
        )

        for line in lines:

            cleaned = normalize(
                line
            )

            if not cleaned:
                continue

            document_lines.append({
                "page": page_number,
                "text": cleaned,
            })

    return document_lines


# ============================================================
# STEP 4
# Locate heading positions in trusted text
# ============================================================

def locate_headings(
    document_lines,
    pdf_headings
):

    located = []

    search_start = 0

    for heading in pdf_headings:

        found_index = None

        target = normalize(
            heading["full_heading"]
        )

        for index in range(
            search_start,
            len(document_lines)
        ):

            line = document_lines[
                index
            ]

            if (
                normalize(
                    line["text"]
                )
                == target
            ):

                found_index = index
                break

        if found_index is None:

            print(
                f"WARNING: Heading not found "
                f"in trusted text: "
                f"{target}"
            )

            continue

        located.append({
            **heading,
            "line_index": found_index,
        })

        search_start = (
            found_index + 1
        )

    return located


# ============================================================
# STEP 5
# Extract text between headings
# ============================================================

def build_sections(
    document_lines,
    located_headings
):

    sections = []

    for index, heading in enumerate(
        located_headings
    ):

        start = (
            heading["line_index"]
            + 1
        )

        if (
            index + 1
            < len(located_headings)
        ):

            end = (
                located_headings[
                    index + 1
                ]["line_index"]
            )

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
            for line in content_lines
        ).strip()

        pages = [
            line["page"]
            for line in content_lines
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
                heading["page"]
            )

            page_end = (
                heading["page"]
            )

        sections.append({
            "section_id":
                heading["section_id"],

            "title":
                heading["title"],

            "level":
                heading["level"],

            "page_start":
                page_start,

            "page_end":
                page_end,

            "text":
                text,
        })

    return sections


# ============================================================
# Inspect one document
# ============================================================

def inspect_document(
    pdf_path: Path
):

    trusted_path = (
        TRUSTED_DIR
        / (
            pdf_path.stem
            + ".txt"
        )
    )

    print()
    print("=" * 100)
    print(
        f"FILE: "
        f"{pdf_path.name}"
    )
    print("=" * 100)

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

    print(
        f"PDF headings detected : "
        f"{len(pdf_headings)}"
    )

    print(
        f"Headings aligned      : "
        f"{len(located_headings)}"
    )

    print(
        f"Sections extracted    : "
        f"{len(sections)}"
    )

    print()

    # Only print a sample.
    for section in sections[:5]:

        print("-" * 100)

        print(
            f"SECTION: "
            f"{section['section_id']} "
            f"{section['title']}"
        )

        print(
            f"LEVEL: "
            f"{section['level']}"
        )

        print(
            f"PAGES: "
            f"{section['page_start']} "
            f"→ "
            f"{section['page_end']}"
        )

        print(
            f"TEXT LENGTH: "
            f"{len(section['text'])}"
        )

        print()

        preview = (
            section["text"][:500]
        )

        print(preview)

        print()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print("ACME SECTION EXTRACTOR")
    print("=" * 100)

    pdf_files = sorted(
        RAW_DIR.glob("*.pdf")
    )

    acme_files = [
        pdf
        for pdf in pdf_files
        if pdf.name
        != PUBLIC_COUNSEL_FILE
    ]

    print(
        f"Acme documents found: "
        f"{len(acme_files)}"
    )

    for pdf_path in acme_files:

        inspect_document(
            pdf_path
        )


if __name__ == "__main__":
    main()