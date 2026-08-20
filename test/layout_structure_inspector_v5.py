from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


PDF_PATH = RAW_DIR / "public_counsel_employee_handbook.pdf"


ROMAN_VALUES = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
}


ROMAN_PATTERN = re.compile(
    r"^([IVXLCDM]+)\.\s+(.+)$"
)

LETTER_PATTERN = re.compile(
    r"^([A-Z])\.\s*(.+)$"
)

NUMBER_PATTERN = re.compile(
    r"^(\d+)\.\s*(.+)$"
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


def merge_line_spans(line):

    spans = line["spans"]

    if not spans:
        return None

    text = "".join(
        span["text"]
        for span in spans
    ).strip()

    if not text:
        return None

    useful_spans = [
        span
        for span in spans
        if span["text"].strip()
    ]

    if not useful_spans:
        return None

    avg_size = sum(
        span["size"]
        for span in useful_spans
    ) / len(useful_spans)

    bold_votes = [
        is_bold(span["font"])
        for span in useful_spans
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
        for span in useful_spans
    )

    y0 = min(
        span["bbox"][1]
        for span in useful_spans
    )

    return {
        "text": text,
        "size": avg_size,
        "bold": bold,
        "x": x0,
        "y": y0,
    }


def is_toc_page(page_number: int) -> bool:
    """
    Based on this document's structure,
    pages 3-4 are the table of contents.
    """

    return page_number in {3, 4}


def roman_value(token: str):

    return ROMAN_VALUES.get(
        token.upper()
    )


def next_letter(letter: str | None):

    if letter is None:
        return "A"

    code = ord(letter)

    if code >= ord("Z"):
        return None

    return chr(code + 1)


def classify_record(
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

    # ======================================================
    # LEVEL 1: ROMAN
    # ======================================================

    roman_match = ROMAN_PATTERN.match(
        text
    )

    if roman_match:

        roman = roman_match.group(1).upper()
        title = roman_match.group(2).strip()

        value = roman_value(
            roman
        )

        if value is not None:

            # First roman section
            if current_roman is None:

                if value == 1:

                    return {
                        "type": "MAIN_HEADING",
                        "level": 1,
                        "section_id": roman,
                        "title": title,
                        "roman": roman,
                        "letter": None,
                        "number": None,
                    }

            else:

                current_value = roman_value(
                    current_roman
                )

                if (
                    current_value is not None
                    and value == current_value + 1
                ):

                    return {
                        "type": "MAIN_HEADING",
                        "level": 1,
                        "section_id": roman,
                        "title": title,
                        "roman": roman,
                        "letter": None,
                        "number": None,
                    }

    # ======================================================
    # LEVEL 2: LETTER
    # ======================================================

    letter_match = LETTER_PATTERN.match(
        text
    )

    if (
        letter_match
        and current_roman is not None
    ):

        letter = letter_match.group(1)
        title = letter_match.group(2).strip()

        expected_letter = (
            next_letter(
                current_letter
            )
        )

        if letter == expected_letter:

            return {
                "type": "SUB_HEADING",
                "level": 2,
                "section_id": (
                    f"{current_roman}.{letter}"
                ),
                "title": title,
                "roman": current_roman,
                "letter": letter,
                "number": None,
            }

    # ======================================================
    # LEVEL 3: NUMBER
    # ======================================================

    number_match = NUMBER_PATTERN.match(
        text
    )

    if (
        number_match
        and current_roman is not None
        and current_letter is not None
    ):

        number = int(
            number_match.group(1)
        )

        title = (
            number_match.group(2)
            .strip()
        )

        expected_number = (
            1
            if current_number is None
            else current_number + 1
        )

        if number == expected_number:

            return {
                "type": "SUB_SUB_HEADING",
                "level": 3,
                "section_id": (
                    f"{current_roman}."
                    f"{current_letter}."
                    f"{number}"
                ),
                "title": title,
                "roman": current_roman,
                "letter": current_letter,
                "number": number,
            }

    return None


def main():

    document = pymupdf.open(
        PDF_PATH
    )

    print("=" * 100)
    print("PUBLIC COUNSEL STRUCTURE INSPECTOR V5")
    print("=" * 100)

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

                record = merge_line_spans(
                    line
                )

                if record is None:
                    continue

                result = classify_record(
                    record,
                    current_roman,
                    current_letter,
                    current_number,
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
                    "page": page_number,
                    "type": result["type"],
                    "level": result["level"],
                    "section_id": result["section_id"],
                    "title": result["title"],
                    "size": record["size"],
                    "x": record["x"],
                })

    document.close()

    for index, heading in enumerate(
        headings,
        start=1
    ):

        print(
            f"{index:>3} | "
            f"Page {heading['page']:>2} | "
            f"Level {heading['level']} | "
            f"{heading['type']:<15} | "
            f"{heading['section_id']:<10} | "
            f"{heading['title']}"
        )

    print()

    print(
        f"TOTAL HEADINGS DETECTED: "
        f"{len(headings)}"
    )


if __name__ == "__main__":
    main()