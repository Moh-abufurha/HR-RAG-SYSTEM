from pathlib import Path
from collections import Counter
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def normalize_line(line: str) -> str:
    """
    Normalize a line so we can compare repeated headers/footers.
    """
    line = line.strip()
    line = re.sub(r"\s+", " ", line)
    return line


def extract_pages(pdf_path: Path):
    """
    Extract text page by page.
    """
    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        pages.append({
            "page_number": page_number,
            "text": text,
        })

    document.close()

    return pages


def find_repeated_lines(pages, min_occurrences=3):
    """
    Find lines that appear repeatedly across pages.
    These may be headers or footers.
    """

    counter = Counter()

    for page in pages:
        lines = page["text"].splitlines()

        for line in lines:
            normalized = normalize_line(line)

            if normalized:
                counter[normalized] += 1

    repeated = [
        (line, count)
        for line, count in counter.items()
        if count >= min_occurrences
    ]

    repeated.sort(key=lambda x: x[1], reverse=True)

    return repeated


def validate_pdf(pdf_path: Path):

    pages = extract_pages(pdf_path)

    total_pages = len(pages)

    empty_pages = []
    short_pages = []

    total_characters = 0
    total_words = 0

    for page in pages:

        text = page["text"].strip()

        characters = len(text)
        words = len(text.split())

        total_characters += characters
        total_words += words

        if not text:
            empty_pages.append(page["page_number"])

        elif characters < 100:
            short_pages.append(
                (page["page_number"], characters, words)
            )

    repeated_lines = find_repeated_lines(pages)

    print("=" * 100)
    print(f"FILE: {pdf_path.name}")
    print("=" * 100)

    print(f"Pages: {total_pages}")
    print(f"Characters: {total_characters}")
    print(f"Words: {total_words}")

    print()

    print("EMPTY PAGES")
    print("-" * 100)

    if empty_pages:
        print(empty_pages)
    else:
        print("None")

    print()

    print("VERY SHORT PAGES")
    print("-" * 100)

    if short_pages:
        for page_number, characters, words in short_pages:
            print(
                f"Page {page_number}: "
                f"{characters} chars | "
                f"{words} words"
            )
    else:
        print("None")

    print()

    print("REPEATED LINES")
    print("-" * 100)

    if repeated_lines:
        for line, count in repeated_lines[:15]:
            print(f"{count:>3}x | {line}")
    else:
        print("None")

    print()


def main():

    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    print("=" * 100)
    print("EXTRACTION VALIDATION")
    print("=" * 100)
    print(f"Data directory: {RAW_DATA_DIR}")
    print(f"PDF files found: {len(pdf_files)}")
    print()

    for pdf_path in pdf_files:
        validate_pdf(pdf_path)


if __name__ == "__main__":
    main()