from pathlib import Path
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


ACME_HEADER = "Acme Corp - Official Policy Document"

PUBLIC_COUNSEL_HEADER = (
    "PUBLIC COUNSEL | COMMUNITY DEVELOPMENT PROJECT | AUGUST 2017"
)


def clean_page_text(text: str, filename: str) -> str:
    """
    Clean known header/footer noise from one extracted PDF page.
    """

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:
        normalized = " ".join(line.split())

        if not normalized:
            continue

        # Remove known repeated Acme header
        if normalized == ACME_HEADER:
            continue

        # Remove known repeated Public Counsel header
        if normalized == PUBLIC_COUNSEL_HEADER:
            continue

        # Remove Acme page-number footer:
        # Page 1, Page 2, Page 15, ...
        if re.fullmatch(r"Page\s+\d+", normalized, flags=re.IGNORECASE):
            continue

        # Public Counsel has standalone page numbers as footers.
        # We do NOT remove every standalone number here,
        # because section numbers may be meaningful.
        # Footer removal for this document is handled separately below.

        cleaned_lines.append(normalized)

    return "\n".join(cleaned_lines)


def clean_public_counsel_footer(page, text: str) -> str:
    """
    Remove standalone page-number footer from the Public Counsel handbook
    only when the number is physically located near the bottom of the page.
    """

    page_height = page.rect.height
    footer_start = page_height * 0.88

    footer_numbers = set()

    for block in page.get_text("blocks"):
        x0, y0, x1, y1, block_text, *_ = block

        normalized = " ".join(block_text.split())

        if y0 >= footer_start and re.fullmatch(r"\d+", normalized):
            footer_numbers.add(normalized)

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:
        normalized = " ".join(line.split())

        if normalized in footer_numbers:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def clean_pdf(pdf_path: Path):
    document = pymupdf.open(pdf_path)

    cleaned_pages = []

    for page_number, page in enumerate(document, start=1):

        raw_text = page.get_text("text")

        cleaned_text = clean_page_text(
            raw_text,
            pdf_path.name
        )

        if pdf_path.name == "public_counsel_employee_handbook.pdf":
            cleaned_text = clean_public_counsel_footer(
                page,
                cleaned_text
            )

        cleaned_pages.append(
            {
                "page": page_number,
                "text": cleaned_text,
            }
        )

    document.close()

    return cleaned_pages


def save_cleaned_text(pdf_path: Path, cleaned_pages):
    output_path = PROCESSED_DATA_DIR / f"{pdf_path.stem}.txt"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for page in cleaned_pages:

            file.write(
                f"\n===== PAGE {page['page']} =====\n\n"
            )

            file.write(page["text"])
            file.write("\n")

    return output_path


def main():

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = sorted(
        RAW_DATA_DIR.glob("*.pdf")
    )

    print("=" * 100)
    print("PDF CLEANING PIPELINE")
    print("=" * 100)

    print(f"PDF files found: {len(pdf_files)}")
    print()

    for pdf_path in pdf_files:

        cleaned_pages = clean_pdf(pdf_path)

        output_path = save_cleaned_text(
            pdf_path,
            cleaned_pages
        )

        print(
            f"Cleaned: {pdf_path.name}"
            f" -> {output_path.name}"
        )


if __name__ == "__main__":
    main()