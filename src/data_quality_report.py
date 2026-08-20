from pathlib import Path
import csv
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

REPORT_PATH = REPORT_DIR / "data_quality_report_v2.csv"


def normalize(text: str) -> str:
    return " ".join(text.split())


def inspect_table(table):
    extracted = table.extract()

    if not extracted:
        return {
            "rows": 0,
            "columns": 0,
            "total_cells": 0,
            "empty_cells": 0,
            "empty_ratio": 0.0,
        }

    total_cells = 0
    empty_cells = 0

    for row in extracted:

        if row is None:
            continue

        for cell in row:

            total_cells += 1

            if cell is None or not normalize(cell):
                empty_cells += 1

    rows = len(extracted)

    columns = max(
        (len(row) for row in extracted if row),
        default=0
    )

    if total_cells:
        empty_ratio = empty_cells / total_cells
    else:
        empty_ratio = 0.0

    return {
        "rows": rows,
        "columns": columns,
        "total_cells": total_cells,
        "empty_cells": empty_cells,
        "empty_ratio": round(empty_ratio, 3),
    }


def extraction_signal(stats):
    """
    Automatic extraction signal.

    IMPORTANT:
    This does NOT decide whether the original table is correct.
    """

    if stats["total_cells"] == 0:
        return "SUSPICIOUS"

    if stats["empty_ratio"] > 0.30:
        return "SUSPICIOUS"

    return "OK"


def analyze_pdf(pdf_path: Path):

    document = pymupdf.open(pdf_path)

    results = []

    for page_number, page in enumerate(document, start=1):

        page_text = page.get_text("text")

        word_count = len(page_text.split())

        table_finder = page.find_tables()

        tables = table_finder.tables

        # ---------------------------------------
        # PAGE WITHOUT TABLES
        # ---------------------------------------

        if not tables:

            results.append({
                "filename": pdf_path.name,
                "page": page_number,
                "content_type": "text",

                "table_index": "",
                "rows": "",
                "columns": "",

                "word_count": word_count,

                "total_cells": "",
                "empty_cells": "",
                "empty_ratio": "",

                "extraction_signal": "OK",

                "source_quality": "NOT_REVIEWED",

                "final_status": "PASS",
                "final_action": "KEEP",

                "review_notes": (
                    "Normal text page. "
                    "No table detected."
                ),
            })

            continue

        # ---------------------------------------
        # TABLES
        # ---------------------------------------

        for table_index, table in enumerate(
            tables,
            start=1
        ):

            stats = inspect_table(table)

            signal = extraction_signal(stats)

            results.append({
                "filename": pdf_path.name,
                "page": page_number,
                "content_type": "table",

                "table_index": table_index,
                "rows": stats["rows"],
                "columns": stats["columns"],

                "word_count": word_count,

                "total_cells": stats["total_cells"],
                "empty_cells": stats["empty_cells"],
                "empty_ratio": stats["empty_ratio"],

                "extraction_signal": signal,

                # IMPORTANT:
                # Must be checked against original PDF.
                "source_quality": "REVIEW_REQUIRED",

                # Do not automatically trust tables.
                "final_status": "REVIEW",

                "final_action": "MANUAL_REVIEW",

                "review_notes": (
                    "Compare extracted table "
                    "with original PDF visually."
                ),
            })

    document.close()

    return results


def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "filename",
        "page",
        "content_type",

        "table_index",
        "rows",
        "columns",

        "word_count",

        "total_cells",
        "empty_cells",
        "empty_ratio",

        "extraction_signal",

        "source_quality",
        "final_status",
        "final_action",

        "review_notes",
    ]

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)


def print_summary(results):

    text_items = sum(
        1
        for row in results
        if row["content_type"] == "text"
    )

    table_items = sum(
        1
        for row in results
        if row["content_type"] == "table"
    )

    suspicious_tables = sum(
        1
        for row in results
        if (
            row["content_type"] == "table"
            and
            row["extraction_signal"] == "SUSPICIOUS"
        )
    )

    print("=" * 100)
    print("DATA QUALITY REPORT V2")
    print("=" * 100)

    print(f"Total items           : {len(results)}")
    print(f"Text pages            : {text_items}")
    print(f"Tables detected       : {table_items}")
    print(f"Suspicious extraction : {suspicious_tables}")

    print()
    print(
        "IMPORTANT: All tables require "
        "manual source-quality review."
    )

    print()
    print("Report saved to:")
    print(REPORT_PATH)


def main():

    pdf_files = sorted(
        RAW_DATA_DIR.glob("*.pdf")
    )

    all_results = []

    print(
        f"PDF files found: "
        f"{len(pdf_files)}"
    )

    print()

    for pdf_path in pdf_files:

        print(
            f"Analyzing: "
            f"{pdf_path.name}"
        )

        results = analyze_pdf(pdf_path)

        all_results.extend(results)

    save_report(all_results)

    print()

    print_summary(all_results)


if __name__ == "__main__":
    main()