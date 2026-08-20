from pathlib import Path
import pymupdf


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def profile_pdf(pdf_path: Path) -> dict:
    """
    Analyze a single PDF and return basic document statistics.
    """

    file_size_kb = pdf_path.stat().st_size / 1024

    document = pymupdf.open(pdf_path)

    page_stats = []
    total_characters = 0
    total_words = 0
    empty_pages = 0

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        characters = len(text)
        words = len(text.split())

        if not text.strip():
            empty_pages += 1

        total_characters += characters
        total_words += words

        page_stats.append({
            "page": page_number,
            "characters": characters,
            "words": words,
        })

    document.close()

    return {
        "filename": pdf_path.name,
        "size_kb": round(file_size_kb, 2),
        "pages": len(page_stats),
        "total_characters": total_characters,
        "total_words": total_words,
        "empty_pages": empty_pages,
        "page_stats": page_stats,
    }


def main():
    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    print("=" * 80)
    print("PDF DATA PROFILER")
    print("=" * 80)

    print(f"Data directory: {RAW_DATA_DIR}")
    print(f"PDF files found: {len(pdf_files)}")
    print()

    for pdf_path in pdf_files:

        result = profile_pdf(pdf_path)

        print("-" * 80)
        print(f"File: {result['filename']}")
        print(f"Size: {result['size_kb']} KB")
        print(f"Pages: {result['pages']}")
        print(f"Characters: {result['total_characters']}")
        print(f"Words: {result['total_words']}")
        print(f"Empty pages: {result['empty_pages']}")

        print("\nPage statistics:")

        for page in result["page_stats"]:
            print(
                f"  Page {page['page']:>3}: "
                f"{page['characters']:>6} chars | "
                f"{page['words']:>5} words"
            )


if __name__ == "__main__":
    main()