from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


FILES_TO_INSPECT = [
    "code-of-conduct.pdf",
    "performance-review-policy.pdf",
    "public_counsel_employee_handbook.pdf",
]


ACME_MAIN_PATTERN = re.compile(
    r"^\d+\.\s+.+$"
)

ACME_SUB_PATTERN = re.compile(
    r"^\d+\.\d+\s+.+$"
)

ROMAN_PATTERN = re.compile(
    r"^[IVXLCDM]+\.\s+.+$",
    re.IGNORECASE
)

LETTER_PATTERN = re.compile(
    r"^[A-Z]\.\s*.+$"
)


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
    """
    Merge all spans on one visual line into one text record.
    """

    spans = line["spans"]

    if not spans:
        return None

    text = "".join(
        span["text"]
        for span in spans
    ).strip()

    if not text:
        return None

    sizes = [
        span["size"]
        for span in spans
        if span["text"].strip()
    ]

    fonts = [
        span["font"]
        for span in spans
        if span["text"].strip()
    ]

    x0 = min(
        span["bbox"][0]
        for span in spans
    )

    y0 = min(
        span["bbox"][1]
        for span in spans
    )

    avg_size = (
        sum(sizes) / len(sizes)
        if sizes
        else 0
    )

    bold_votes = [
        is_bold(font)
        for font in fonts
    ]

    bold = (
        sum(bold_votes)
        >= max(1, len(bold_votes) / 2)
    )

    return {
        "text": text,
        "size": avg_size,
        "bold": bold,
        "x": x0,
        "y": y0,
    }


def classify_acme(record):
    """
    Acme layout rules based on observed PDF structure.
    """

    text = record["text"]
    size = record["size"]
    bold = record["bold"]

    if (
        ACME_SUB_PATTERN.match(text)
        and bold
        and size >= 11.5
    ):
        return "SUB_HEADING"

    if (
        ACME_MAIN_PATTERN.match(text)
        and bold
        and size >= 13.5
    ):
        return "MAIN_HEADING"

    return "CONTENT"


def classify_public_counsel(record):
    """
    Public Counsel layout rules.

    We rely more heavily on boldness because TOC entries
    look similar textually but are usually not bold.
    """

    text = record["text"]
    size = record["size"]
    bold = record["bold"]

    if (
        ROMAN_PATTERN.match(text)
        and bold
        and size >= 11
    ):
        return "MAIN_HEADING"

    if (
        LETTER_PATTERN.match(text)
        and bold
        and size >= 11
    ):
        return "SUB_HEADING"

    return "CONTENT"


def detect_family(filename):

    if (
        filename
        == "public_counsel_employee_handbook.pdf"
    ):
        return "public_counsel"

    return "acme"


def inspect_pdf(pdf_path: Path):

    family = detect_family(
        pdf_path.name
    )

    document = pymupdf.open(
        pdf_path
    )

    print()
    print("=" * 100)
    print(f"FILE: {pdf_path.name}")
    print(f"FAMILY: {family}")
    print("=" * 100)

    heading_count = 0

    for page_number, page in enumerate(
        document,
        start=1
    ):

        data = page.get_text("dict")

        for block in data["blocks"]:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                record = merge_line_spans(
                    line
                )

                if record is None:
                    continue

                if family == "acme":

                    label = classify_acme(
                        record
                    )

                else:

                    label = (
                        classify_public_counsel(
                            record
                        )
                    )

                if label == "CONTENT":
                    continue

                heading_count += 1

                print(
                    f"{heading_count:>3} | "
                    f"Page {page_number:>2} | "
                    f"{label:<12} | "
                    f"SIZE={record['size']:.2f} | "
                    f"BOLD={record['bold']} | "
                    f"X={record['x']:.2f} | "
                    f"{record['text']}"
                )

    document.close()

    print()
    print(
        f"TOTAL HEADINGS DETECTED: "
        f"{heading_count}"
    )


def main():

    print("=" * 100)
    print("LAYOUT-AWARE STRUCTURE INSPECTOR V4")
    print("=" * 100)

    for filename in FILES_TO_INSPECT:

        pdf_path = (
            RAW_DIR
            / filename
        )

        if not pdf_path.exists():

            print(
                f"Missing file: "
                f"{pdf_path}"
            )

            continue

        inspect_pdf(
            pdf_path
        )


if __name__ == "__main__":
    main()