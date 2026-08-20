from pathlib import Path
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


FILES_TO_INSPECT = [
    "acceptable-use-policy.pdf",
    "pto-and-leave-policy.pdf",
    "public_counsel_employee_handbook.pdf",
]


def inspect_pdf(filename: str, pages_to_show: int = 5):
    pdf_path = RAW_DATA_DIR / filename

    print("=" * 100)
    print(f"FILE: {filename}")
    print("=" * 100)

    document = pymupdf.open(pdf_path)

    print(f"Total pages: {len(document)}")
    print()

    for page_index in range(min(pages_to_show, len(document))):

        page = document[page_index]
        text = page.get_text("text")

        print("-" * 100)
        print(f"PAGE {page_index + 1}")
        print("-" * 100)

        print(text)

        print()


    document.close()


def main():

    for filename in FILES_TO_INSPECT:
        inspect_pdf(filename)


if __name__ == "__main__":
    main()