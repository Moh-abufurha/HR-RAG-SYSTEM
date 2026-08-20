from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PDF_PATH = RAW_DIR / "public_counsel_employee_handbook.pdf"


ROMAN_SEQUENCE = [
    "I",
    "II",
    "III",
    "IV",
    "V",
    "VI",
    "VII",
    "VIII",
    "IX",
    "X",
]


PREFIX_PATTERN = re.compile(
    r"^([A-Z]+|\d+)\.\s*(.+)$"
)

PAGE_NUMBER_PATTERN = re.compile(
    r"(\d+)\s*$"
)


def is_bold(font_name: str) -> bool:

    if not font_name:
        return False

    return "bold" in font_name.lower()


# ============================================================
# STEP 1
# Collect every span from the page
# ============================================================

def get_page_spans(page):

    data = page.get_text("dict")

    spans = []

    for block in data["blocks"]:

        if "lines" not in block:
            continue

        for line in block["lines"]:

            for span in line["spans"]:

                text = span["text"].strip()

                if not text:
                    continue

                x0, y0, x1, y1 = span["bbox"]

                spans.append({
                    "text": text,
                    "x": x0,
                    "y": y0,
                    "font": span["font"],
                    "size": span["size"],
                    "bold": is_bold(
                        span["font"]
                    ),
                })

    return spans


# ============================================================
# STEP 2
# Group spans that visually belong to the same TOC row
# ============================================================

def group_spans_into_rows(
    spans,
    y_tolerance=2.0
):

    rows = []

    spans = sorted(
        spans,
        key=lambda item: (
            item["y"],
            item["x"]
        )
    )

    for span in spans:

        matched_row = None

        for row in rows:

            if abs(
                row["y"] - span["y"]
            ) <= y_tolerance:

                matched_row = row
                break

        if matched_row is None:

            rows.append({
                "y": span["y"],
                "spans": [span],
            })

        else:

            matched_row[
                "spans"
            ].append(span)

    return rows


# ============================================================
# STEP 3
# Convert visual row into one logical text line
# ============================================================

def reconstruct_row(row):

    spans = sorted(
        row["spans"],
        key=lambda item: item["x"]
    )

    text = " ".join(
        span["text"]
        for span in spans
    )

    # Was any important part of the row bold?
    bold = any(
        span["bold"]
        for span in spans
    )

    return {
        "text": text.strip(),
        "bold": bold,
        "y": row["y"],
    }


# ============================================================
# Cleaning
# ============================================================

def remove_dot_leaders(text):

    # Remove long sequences such as:
    # ....................
    # ……………………
    text = re.sub(
        r"\.{3,}",
        " ",
        text
    )

    text = re.sub(
        r"…+",
        " ",
        text
    )

    text = " ".join(
        text.split()
    )

    return text.strip()


def split_page_hint(text):

    match = PAGE_NUMBER_PATTERN.search(
        text
    )

    if not match:
        return None, None

    page_hint = int(
        match.group(1)
    )

    without_page = (
        text[:match.start()]
        .strip()
    )

    without_page = (
        remove_dot_leaders(
            without_page
        )
    )

    return without_page, page_hint


# ============================================================
# Hierarchy parser
# ============================================================

def parse_toc_row(
    row,
    current_roman,
    current_letter,
):

    text, page_hint = split_page_hint(
        row["text"]
    )

    if (
        text is None
        or page_hint is None
    ):
        return None

    match = PREFIX_PATTERN.match(
        text
    )

    if not match:
        return None

    prefix = (
        match.group(1)
        .strip()
    )

    title = (
        match.group(2)
        .strip()
    )

    # --------------------------------------------------------
    # LEVEL 1
    # Roman headings in this TOC are bold.
    # --------------------------------------------------------

    if (
        row["bold"]
        and prefix in ROMAN_SEQUENCE
    ):

        return {
            "level": 1,
            "section_id": prefix,
            "title": title,
            "page_hint": page_hint,
            "roman": prefix,
            "letter": None,
        }

    # --------------------------------------------------------
    # LEVEL 2
    # Letter headings
    # --------------------------------------------------------

    if (
        len(prefix) == 1
        and prefix.isalpha()
        and current_roman is not None
    ):

        letter = prefix

        return {
            "level": 2,
            "section_id": (
                f"{current_roman}."
                f"{letter}"
            ),
            "title": title,
            "page_hint": page_hint,
            "roman": current_roman,
            "letter": letter,
        }

    # --------------------------------------------------------
    # LEVEL 3
    # Number headings
    # --------------------------------------------------------

    if (
        prefix.isdigit()
        and current_roman is not None
        and current_letter is not None
    ):

        number = int(prefix)

        return {
            "level": 3,
            "section_id": (
                f"{current_roman}."
                f"{current_letter}."
                f"{number}"
            ),
            "title": title,
            "page_hint": page_hint,
            "roman": current_roman,
            "letter": current_letter,
        }

    return None


# ============================================================
# Extract TOC
# ============================================================

def extract_toc():

    document = pymupdf.open(
        PDF_PATH
    )

    # PDF pages 3 and 4
    toc_pages = [
        document[2],
        document[3],
    ]

    current_roman = None
    current_letter = None

    sections = []

    for page in toc_pages:

        spans = get_page_spans(
            page
        )

        visual_rows = (
            group_spans_into_rows(
                spans
            )
        )

        for visual_row in visual_rows:

            row = reconstruct_row(
                visual_row
            )

            result = parse_toc_row(
                row,
                current_roman,
                current_letter
            )

            if result is None:
                continue

            if result["level"] == 1:

                current_roman = (
                    result["roman"]
                )

                current_letter = None

            elif result["level"] == 2:

                current_letter = (
                    result["letter"]
                )

            sections.append(
                result
            )

    document.close()

    return sections


# ============================================================
# Output
# ============================================================

def main():

    print("=" * 100)
    print(
        "PUBLIC COUNSEL TOC "
        "STRUCTURE EXTRACTOR V2"
    )
    print("=" * 100)

    sections = extract_toc()

    for index, section in enumerate(
        sections,
        start=1
    ):

        print(
            f"{index:>3} | "
            f"Level {section['level']} | "
            f"{section['section_id']:<10} | "
            f"Page hint "
            f"{section['page_hint']:>2} | "
            f"{section['title']}"
        )

    print()

    print(
        "TOTAL TOC SECTIONS: "
        f"{len(sections)}"
    )


if __name__ == "__main__":
    main()