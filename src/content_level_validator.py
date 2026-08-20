from pathlib import Path
import csv
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "data_quality_report_final.csv"
)


def normalize(text: str) -> str:
    """
    Normalize text before comparison.
    """
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_table_decisions():
    decisions = []

    with REPORT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["content_type"] != "table":
                continue

            decisions.append({
                "filename": row["filename"],
                "page": int(row["page"]),
                "table_index": int(float(row["table_index"])),
                "action": row["final_action"],
            })

    return decisions


def load_trusted_document(pdf_filename):

    txt_filename = (
        Path(pdf_filename).stem + ".txt"
    )

    path = TRUSTED_DIR / txt_filename

    return path.read_text(
        encoding="utf-8"
    )


def get_trusted_page(
    document_text,
    page_number
):

    current_marker = (
        f"===== PAGE {page_number} ====="
    )

    next_marker = (
        f"===== PAGE {page_number + 1} ====="
    )

    start = document_text.find(
        current_marker
    )

    if start == -1:
        return ""

    start += len(current_marker)

    end = document_text.find(
        next_marker,
        start
    )

    if end == -1:
        end = len(document_text)

    return document_text[
        start:end
    ].strip()


def get_table_text(table):

    rows = table.extract()

    pieces = []

    for row in rows:

        if not row:
            continue

        for cell in row:

            if cell:

                cleaned = normalize(cell)

                if cleaned:
                    pieces.append(cleaned)

    return " ".join(pieces)

def get_outside_table_text(
    page,
    table_rectangles
):
    """
    Collect text blocks that do NOT overlap
    ANY table on the page.

    This prevents another table on the same page
    from being treated as surrounding normal text.
    """

    pieces = []

    for block in page.get_text("blocks"):

        x0, y0, x1, y1, text, *_ = block

        block_rect = pymupdf.Rect(
            x0,
            y0,
            x1,
            y1
        )

        overlaps_any_table = False

        for table_rect in table_rectangles:

            overlap = not (
                block_rect.x1 <= table_rect.x0
                or
                block_rect.x0 >= table_rect.x1
                or
                block_rect.y1 <= table_rect.y0
                or
                block_rect.y0 >= table_rect.y1
            )

            if overlap:
                overlaps_any_table = True
                break

        if overlaps_any_table:
            continue

        cleaned = normalize(text)

        if cleaned:
            pieces.append(cleaned)

    return pieces


def sample_phrases(
    text,
    phrase_length=5
):
    """
    Convert text into small word sequences
    that we can search for in trusted output.
    """

    words = text.split()

    if len(words) < phrase_length:
        return []

    phrases = []

    for i in range(
        0,
        len(words) - phrase_length + 1,
        phrase_length
    ):

        phrase = " ".join(
            words[i:i + phrase_length]
        )

        phrases.append(phrase)

    return phrases


def check_excluded_table(
    table_text,
    trusted_page
):
    """
    For an excluded table, table phrases
    should mostly NOT survive.
    """

    phrases = sample_phrases(
        table_text
    )

    if not phrases:
        return "NO_DATA", 0, 0

    trusted_normalized = normalize(
        trusted_page
    )

    found = sum(
        1
        for phrase in phrases
        if phrase in trusted_normalized
    )

    ratio = found / len(phrases)

    if ratio <= 0.10:
        status = "PASS"
    else:
        status = "FAIL"

    return status, found, len(phrases)


def check_kept_table(
    table_text,
    trusted_page
):
    """
    For a KEEP table, most table phrases
    should remain.
    """

    phrases = sample_phrases(
        table_text
    )

    if not phrases:
        return "NO_DATA", 0, 0

    trusted_normalized = normalize(
        trusted_page
    )

    found = sum(
        1
        for phrase in phrases
        if phrase in trusted_normalized
    )

    ratio = found / len(phrases)

    if ratio >= 0.70:
        status = "PASS"
    else:
        status = "FAIL"

    return status, found, len(phrases)


def check_surrounding_text(
    outside_blocks,
    trusted_page
):
    """
    Check whether text outside the table
    survived the transformation.
    """

    trusted_normalized = normalize(
        trusted_page
    )

    checked = 0
    found = 0

    for block in outside_blocks:

        phrases = sample_phrases(
            block
        )

        # Ignore tiny blocks such as
        # page numbers or tiny labels.
        if not phrases:
            continue

        for phrase in phrases[:3]:

            checked += 1

            if phrase in trusted_normalized:
                found += 1

    if checked == 0:
        return "NO_DATA", 0, 0

    ratio = found / checked

    if ratio >= 0.80:
        status = "PASS"
    else:
        status = "FAIL"

    return status, found, checked


def validate():

    decisions = load_table_decisions()

    results = []

    grouped_documents = {}

    for decision in decisions:

        grouped_documents.setdefault(
            decision["filename"],
            []
        ).append(decision)

    for filename, file_decisions in grouped_documents.items():

        print(f"Validating: {filename}")

        pdf_path = RAW_DIR / filename

        document = pymupdf.open(
            pdf_path
        )

        trusted_document = (
            load_trusted_document(
                filename
            )
        )

        for decision in file_decisions:

            page_number = decision["page"]
            table_index = decision["table_index"]
            action = decision["action"]

            page = document[
                page_number - 1
            ]

            tables = (
                page.find_tables().tables
            )
            table_rectangles = [
                pymupdf.Rect(table.bbox)
                for table in tables
            ]

            if table_index > len(tables):

                results.append({
                    "filename": filename,
                    "page": page_number,
                    "table": table_index,
                    "action": action,
                    "table_status": "TABLE_NOT_FOUND",
                    "surrounding_status": "NOT_CHECKED",
                })

                continue

            table = tables[
                table_index - 1
            ]

            table_rect = pymupdf.Rect(
                table.bbox
            )

            table_text = get_table_text(
                table
            )

            trusted_page = get_trusted_page(
                trusted_document,
                page_number
            )

            outside_blocks = (
                get_outside_table_text(
                    page,
                    table_rectangles
                )
            )

            if action == "EXCLUDE_TABLE":

                table_status, _, _ = (
                    check_excluded_table(
                        table_text,
                        trusted_page
                    )
                )

            elif action == "KEEP":

                table_status, _, _ = (
                    check_kept_table(
                        table_text,
                        trusted_page
                    )
                )

            else:

                table_status = (
                    "UNKNOWN_ACTION"
                )

            surrounding_status, _, _ = (
                check_surrounding_text(
                    outside_blocks,
                    trusted_page
                )
            )

            results.append({
                "filename": filename,
                "page": page_number,
                "table": table_index,
                "action": action,
                "table_status": table_status,
                "surrounding_status": surrounding_status,
            })

        document.close()

    return results


def print_results(results):

    print()
    print("=" * 100)
    print("CONTENT-LEVEL VALIDATION")
    print("=" * 100)

    table_pass = sum(
        1 for row in results
        if row["table_status"] == "PASS"
    )

    table_fail = sum(
        1 for row in results
        if row["table_status"] == "FAIL"
    )

    surrounding_pass = sum(
        1 for row in results
        if row["surrounding_status"] == "PASS"
    )

    surrounding_fail = sum(
        1 for row in results
        if row["surrounding_status"] == "FAIL"
    )

    print(
        f"Tables checked           : "
        f"{len(results)}"
    )

    print(
        f"Table validation PASS    : "
        f"{table_pass}"
    )

    print(
        f"Table validation FAIL    : "
        f"{table_fail}"
    )

    print()

    print(
        f"Surrounding text PASS    : "
        f"{surrounding_pass}"
    )

    print(
        f"Surrounding text FAIL    : "
        f"{surrounding_fail}"
    )

    print()

    failures = [
        row
        for row in results
        if (
            row["table_status"] != "PASS"
            or
            row["surrounding_status"] != "PASS"
        )
    ]

    if failures:

        print("ITEMS NEEDING REVIEW")
        print("-" * 100)

        for row in failures:

            print(
                f"{row['filename']} | "
                f"page {row['page']} | "
                f"table {row['table']} | "
                f"{row['action']} | "
                f"table={row['table_status']} | "
                f"surrounding="
                f"{row['surrounding_status']}"
            )

        print()

        print(
            "STATUS: CONTENT VALIDATION "
            "NEEDS REVIEW"
        )

    else:

        print(
            "STATUS: CONTENT-LEVEL "
            "VALIDATION PASSED"
        )


def main():

    print("=" * 100)
    print("TRUSTED DATASET CONTENT VALIDATOR")
    print("=" * 100)
    print()

    results = validate()

    print_results(results)


if __name__ == "__main__":
    main()