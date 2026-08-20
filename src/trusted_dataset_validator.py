from pathlib import Path
import csv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "data_quality_report_final.csv"
)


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


def load_trusted_file(pdf_filename: str):

    txt_filename = (
        Path(pdf_filename).stem + ".txt"
    )

    trusted_path = TRUSTED_DIR / txt_filename

    if not trusted_path.exists():

        return None

    return trusted_path.read_text(
        encoding="utf-8"
    )


def get_page_text(
    document_text: str,
    page_number: int
):

    page_marker = (
        f"===== PAGE {page_number} ====="
    )

    next_page_marker = (
        f"===== PAGE {page_number + 1} ====="
    )

    start = document_text.find(
        page_marker
    )

    if start == -1:
        return None

    start += len(page_marker)

    end = document_text.find(
        next_page_marker,
        start
    )

    if end == -1:
        end = len(document_text)

    return document_text[
        start:end
    ].strip()


def validate_files_exist(decisions):

    expected_files = {
        row["filename"]
        for row in decisions
    }

    missing_files = []

    for pdf_filename in expected_files:

        txt_filename = (
            Path(pdf_filename).stem
            + ".txt"
        )

        trusted_path = (
            TRUSTED_DIR
            / txt_filename
        )

        if not trusted_path.exists():

            missing_files.append(
                txt_filename
            )

    return missing_files


def validate_page_markers(decisions):

    problems = []

    checked = set()

    for row in decisions:

        key = (
            row["filename"],
            row["page"]
        )

        if key in checked:
            continue

        checked.add(key)

        document_text = load_trusted_file(
            row["filename"]
        )

        if document_text is None:

            problems.append(
                (
                    row["filename"],
                    row["page"],
                    "Trusted file missing"
                )
            )

            continue

        page_text = get_page_text(
            document_text,
            row["page"]
        )

        if page_text is None:

            problems.append(
                (
                    row["filename"],
                    row["page"],
                    "Page marker missing"
                )
            )

    return problems


def validate_excluded_tables(decisions):

    excluded_tables = [
        row
        for row in decisions
        if row["action"]
        == "EXCLUDE_TABLE"
    ]

    return excluded_tables


def validate_kept_tables(decisions):

    kept_tables = [
        row
        for row in decisions
        if row["action"]
        == "KEEP"
    ]

    return kept_tables


def print_summary(
    decisions,
    missing_files,
    page_problems,
    excluded_tables,
    kept_tables
):

    print("=" * 100)
    print("TRUSTED DATASET VALIDATION")
    print("=" * 100)

    print(
        f"Table decisions checked : "
        f"{len(decisions)}"
    )

    print(
        f"KEEP tables             : "
        f"{len(kept_tables)}"
    )

    print(
        f"EXCLUDED tables         : "
        f"{len(excluded_tables)}"
    )

    print(
        f"Missing trusted files   : "
        f"{len(missing_files)}"
    )

    print(
        f"Page marker problems    : "
        f"{len(page_problems)}"
    )

    print()

    if missing_files:

        print("MISSING FILES")
        print("-" * 100)

        for filename in missing_files:
            print(filename)

        print()

    if page_problems:

        print("PAGE PROBLEMS")
        print("-" * 100)

        for filename, page, problem in page_problems:

            print(
                f"{filename} | "
                f"page {page} | "
                f"{problem}"
            )

        print()

    print("EXPECTED FINAL COUNTS")
    print("-" * 100)

    print("KEEP tables     : 6")
    print("EXCLUDED tables : 18")

    print()

    if (
        len(kept_tables) == 6
        and
        len(excluded_tables) == 18
        and
        not missing_files
        and
        not page_problems
    ):

        print(
            "STATUS: BASIC TRUSTED DATASET "
            "VALIDATION PASSED"
        )

    else:

        print(
            "STATUS: VALIDATION FAILED "
            "OR NEEDS REVIEW"
        )


def main():

    decisions = load_table_decisions()

    missing_files = (
        validate_files_exist(
            decisions
        )
    )

    page_problems = (
        validate_page_markers(
            decisions
        )
    )

    excluded_tables = (
        validate_excluded_tables(
            decisions
        )
    )

    kept_tables = (
        validate_kept_tables(
            decisions
        )
    )

    print_summary(
        decisions,
        missing_files,
        page_problems,
        excluded_tables,
        kept_tables
    )


if __name__ == "__main__":
    main()