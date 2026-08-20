from pathlib import Path
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


FILES_TO_INSPECT = [
    "code-of-conduct.pdf",
    "public_counsel_employee_handbook.pdf",
]


def is_bold(font_name: str) -> bool:
    """
    Simple bold detection based on font name.
    """
    if not font_name:
        return False

    font_name = font_name.lower()

    bold_keywords = [
        "bold",
        "black",
        "semibold",
        "demi",
    ]

    return any(
        keyword in font_name
        for keyword in bold_keywords
    )


def inspect_page(page, page_number):

    data = page.get_text("dict")

    print()
    print("=" * 100)
    print(f"PAGE {page_number}")
    print("=" * 100)

    for block in data["blocks"]:

        if "lines" not in block:
            continue

        for line in block["lines"]:

            for span in line["spans"]:

                text = span["text"].strip()

                if not text:
                    continue

                font = span["font"]
                size = span["size"]

                x0, y0, x1, y1 = span["bbox"]

                bold = is_bold(font)

                print(
                    f"TEXT: {repr(text)}"
                )

                print(
                    f"FONT: {font}"
                )

                print(
                    f"SIZE: {size:.2f}"
                )

                print(
                    f"BOLD: {bold}"
                )

                print(
                    f"X: {x0:.2f}"
                )

                print(
                    f"Y: {y0:.2f}"
                )

                print("-" * 100)


def inspect_pdf(pdf_path: Path):

    document = pymupdf.open(
        pdf_path
    )

    print()
    print("#" * 100)
    print(f"FILE: {pdf_path.name}")
    print("#" * 100)

    # For now inspect only first few pages
    # to avoid huge output.
    pages_to_check = min(
        6,
        len(document)
    )

    for page_index in range(
        pages_to_check
    ):

        page = document[
            page_index
        ]

        inspect_page(
            page,
            page_index + 1
        )

    document.close()


def main():

    print("=" * 100)
    print("LAYOUT HEADING INSPECTOR")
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