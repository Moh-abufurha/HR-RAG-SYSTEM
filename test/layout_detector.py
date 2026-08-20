from pathlib import Path
from collections import Counter
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TOP_RATIO = 0.12
BOTTOM_RATIO = 0.12
MIN_OCCURRENCES = 3


def normalize_text(text: str) -> str:
    """
    Normalize whitespace only.
    """
    return " ".join(text.split())


def normalize_pattern(text: str) -> str:
    """
    Normalize changing numeric parts so repeated patterns
    such as 'Page 1', 'Page 2', 'Page 3' become the same pattern.
    """
    text = normalize_text(text)

    # Convert numbers to a placeholder.
    text = re.sub(r"\d+", "<NUMBER>", text)

    return text


def extract_candidate_lines(pdf_path: Path):
    document = pymupdf.open(pdf_path)

    header_candidates = []
    footer_candidates = []

    for page in document:
        page_height = page.rect.height

        top_limit = page_height * TOP_RATIO
        bottom_limit = page_height * (1 - BOTTOM_RATIO)

        blocks = page.get_text("blocks")

        for block in blocks:
            x0, y0, x1, y1, text, *_ = block

            text = normalize_text(text)

            if not text:
                continue

            if y1 <= top_limit:
                header_candidates.append(text)

            elif y0 >= bottom_limit:
                footer_candidates.append(text)

    document.close()

    return header_candidates, footer_candidates


def find_repeated_text(candidates):
    counter = Counter(candidates)

    repeated = [
        (text, count)
        for text, count in counter.items()
        if count >= MIN_OCCURRENCES
    ]

    return sorted(repeated, key=lambda item: item[1], reverse=True)


def find_repeated_patterns(candidates):
    pattern_counter = Counter()

    for text in candidates:
        pattern = normalize_pattern(text)

        if pattern:
            pattern_counter[pattern] += 1

    repeated_patterns = [
        (pattern, count)
        for pattern, count in pattern_counter.items()
        if count >= MIN_OCCURRENCES
    ]

    return sorted(
        repeated_patterns,
        key=lambda item: item[1],
        reverse=True
    )


def inspect_layout(pdf_path: Path):
    headers, footers = extract_candidate_lines(pdf_path)

    repeated_headers = find_repeated_text(headers)
    repeated_footer_patterns = find_repeated_patterns(footers)

    print("=" * 100)
    print(f"FILE: {pdf_path.name}")
    print("=" * 100)

    print("\nPOSSIBLE HEADERS")
    print("-" * 100)

    if repeated_headers:
        for text, count in repeated_headers:
            print(f"{count:>3}x | {text}")
    else:
        print("None")

    print("\nPOSSIBLE FOOTER PATTERNS")
    print("-" * 100)

    if repeated_footer_patterns:
        for pattern, count in repeated_footer_patterns:
            print(f"{count:>3}x | {pattern}")
    else:
        print("None")

    print()


def main():
    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    print("=" * 100)
    print("HEADER / FOOTER PATTERN DETECTOR")
    print("=" * 100)
    print(f"PDF files found: {len(pdf_files)}")
    print()

    for pdf_path in pdf_files:
        inspect_layout(pdf_path)


if __name__ == "__main__":
    main()