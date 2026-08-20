from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

PDF_PATH = RAW_DIR / "public_counsel_employee_handbook.pdf"


# ============================================================
# ROMAN NUMERAL UTILITIES
# ============================================================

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


def roman_index(value: str):
    try:
        return ROMAN_SEQUENCE.index(value)
    except ValueError:
        return None


# ============================================================
# PATTERNS
# ============================================================

ROMAN_PATTERN = re.compile(
    r"^([IVXLCDM]+)\.\s+(.+)$"
)

LETTER_PATTERN = re.compile(
    r"^([A-Z])\.\s*(.+)$"
)

NUMBER_PATTERN = re.compile(
    r"^(\d+)\.\s*(.+)$"
)


# ============================================================
# FONT / LAYOUT
# ============================================================

def is_bold(font_name: str) -> bool:
    if not font_name:
        return False

    font_name = font_name.lower()

    return any(
        keyword in font_name
        for keyword in [
            "bold",
            "black",
            "semibold",
            "demi",
        ]
    )


def merge_line_spans(line):
    spans = line.get("spans", [])

    if not spans:
        return None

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

    x0 = min(
        span["bbox"][0]
        for span in useful
    )

    y0 = min(
        span["bbox"][1]
        for span in useful
    )

    return {
        "text": text,
        "size": avg_size,
        "bold": bold,
        "x": x0,
        "y": y0,
    }


# ============================================================
# TOC
# ============================================================

def is_toc_page(page_number: int) -> bool:
    return page_number in {3, 4}


# ============================================================
# SEQUENCE HELPERS
# ============================================================

def expected_next_roman(
    current_roman
):
    if current_roman is None:
        return "I"

    idx = roman_index(
        current_roman
    )

    if idx is None:
        return None

    next_idx = idx + 1

    if next_idx >= len(
        ROMAN_SEQUENCE
    ):
        return None

    return ROMAN_SEQUENCE[
        next_idx
    ]


def expected_next_letter(
    current_letter
):
    if current_letter is None:
        return "A"

    if current_letter == "Z":
        return None

    return chr(
        ord(current_letter) + 1
    )


def expected_next_number(
    current_number
):
    if current_number is None:
        return 1

    return current_number + 1


# ============================================================
# CLASSIFIER
# ============================================================

def classify_heading(
    record,
    current_roman,
    current_letter,
    current_number,
):

    text = record["text"]
    bold = record["bold"]
    size = record["size"]

    if not bold:
        return None

    # --------------------------------------------------------
    # 1. ROMAN LEVEL
    # --------------------------------------------------------

    roman_match = ROMAN_PATTERN.match(
        text
    )

    if roman_match:

        roman = (
            roman_match
            .group(1)
            .upper()
        )

        title = (
            roman_match
            .group(2)
            .strip()
        )

        expected = (
            expected_next_roman(
                current_roman
            )
        )

        if roman == expected:

            return {
                "type": "MAIN_HEADING",
                "level": 1,
                "section_id": roman,
                "title": title,
                "roman": roman,

                # reset lower levels
                "letter": None,
                "number": None,
            }

    # --------------------------------------------------------
    # 2. LETTER LEVEL
    # --------------------------------------------------------

    letter_match = (
        LETTER_PATTERN.match(
            text
        )
    )

    if (
        letter_match
        and current_roman
        is not None
    ):

        letter = (
            letter_match.group(1)
        )

        title = (
            letter_match.group(2)
            .strip()
        )

        expected = (
            expected_next_letter(
                current_letter
            )
        )

        if letter == expected:

            return {
                "type": "SUB_HEADING",
                "level": 2,

                "section_id": (
                    f"{current_roman}."
                    f"{letter}"
                ),

                "title": title,

                "roman": (
                    current_roman
                ),

                "letter": letter,

                # reset numeric level
                "number": None,
            }

    # --------------------------------------------------------
    # 3. NUMBER LEVEL
    # --------------------------------------------------------

    number_match = (
        NUMBER_PATTERN.match(
            text
        )
    )

    if (
        number_match
        and current_roman
        is not None
        and current_letter
        is not None
    ):

        number = int(
            number_match.group(1)
        )

        title = (
            number_match.group(2)
            .strip()
        )

        expected = (
            expected_next_number(
                current_number
            )
        )

        if number == expected:

            return {
                "type":
                    "SUB_SUB_HEADING",

                "level": 3,

                "section_id": (
                    f"{current_roman}."
                    f"{current_letter}."
                    f"{number}"
                ),

                "title": title,

                "roman":
                    current_roman,

                "letter":
                    current_letter,

                "number":
                    number,
            }

    return None


# ============================================================
# MAIN PARSER
# ============================================================

def parse_document():

    document = pymupdf.open(
        PDF_PATH
    )

    current_roman = None
    current_letter = None
    current_number = None

    headings = []

    for page_number, page in enumerate(
        document,
        start=1
    ):

        if is_toc_page(
            page_number
        ):
            continue

        data = page.get_text(
            "dict"
        )

        for block in data["blocks"]:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                record = (
                    merge_line_spans(
                        line
                    )
                )

                if record is None:
                    continue

                result = (
                    classify_heading(
                        record,
                        current_roman,
                        current_letter,
                        current_number,
                    )
                )

                if result is None:
                    continue

                current_roman = (
                    result["roman"]
                )

                current_letter = (
                    result["letter"]
                )

                current_number = (
                    result["number"]
                )

                headings.append({
                    "page":
                        page_number,

                    "level":
                        result["level"],

                    "type":
                        result["type"],

                    "section_id":
                        result[
                            "section_id"
                        ],

                    "title":
                        result["title"],

                    "size":
                        record["size"],

                    "x":
                        record["x"],
                })

    document.close()

    return headings


# ============================================================
# OUTPUT
# ============================================================

def main():

    print("=" * 100)

    print(
        "PUBLIC COUNSEL FINAL "
        "STRUCTURE PARSER"
    )

    print("=" * 100)

    headings = (
        parse_document()
    )

    for index, heading in enumerate(
        headings,
        start=1
    ):

        print(
            f"{index:>3} | "
            f"Page "
            f"{heading['page']:>2} | "
            f"Level "
            f"{heading['level']} | "
            f"{heading['type']:<15} | "
            f"{heading['section_id']:<10} | "
            f"{heading['title']}"
        )

    print()

    print(
        "TOTAL HEADINGS DETECTED: "
        f"{len(headings)}"
    )


if __name__ == "__main__":
    main()