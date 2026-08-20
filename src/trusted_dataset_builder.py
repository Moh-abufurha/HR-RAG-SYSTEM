from pathlib import Path
import csv
import re
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "data_quality_report_final.csv"
)

TRUSTED_DATA_DIR = PROJECT_ROOT / "data" / "trusted"


ACME_HEADER = "Acme Corp - Official Policy Document"

PUBLIC_COUNSEL_HEADER = (
    "PUBLIC COUNSEL | COMMUNITY DEVELOPMENT PROJECT | AUGUST 2017"
)


def load_quality_decisions():
    """
    Read final table decisions from the quality report.

    Returns:
    {
        ("filename.pdf", 1, 1): "KEEP",
        ("filename.pdf", 2, 1): "EXCLUDE_TABLE",
        ...
    }
    """

    decisions = {}

    with REPORT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["content_type"] != "table":
                continue

            filename = row["filename"]
            page_number = int(row["page"])
            table_index = int(float(row["table_index"]))

            decisions[
                (filename, page_number, table_index)
            ] = row["final_action"]

    return decisions


def normalize_line(text: str) -> str:
    return " ".join(text.split())


def is_known_header(text: str) -> bool:

    normalized = normalize_line(text)

    return normalized in {
        ACME_HEADER,
        PUBLIC_COUNSEL_HEADER,
    }


def is_page_footer(text: str) -> bool:

    normalized = normalize_line(text)

    if re.fullmatch(
        r"Page\s+\d+",
        normalized,
        flags=re.IGNORECASE
    ):
        return True

    return False


def rectangles_overlap(rect1, rect2) -> bool:
    """
    Check whether two rectangles overlap.
    """

    return not (
        rect1.x1 <= rect2.x0
        or rect1.x0 >= rect2.x1
        or rect1.y1 <= rect2.y0
        or rect1.y0 >= rect2.y1
    )


def get_excluded_table_rectangles(
    page,
    filename: str,
    page_number: int,
    decisions: dict
):
    """
    Detect tables on the page and return bounding boxes
    for tables marked EXCLUDE_TABLE.
    """

    excluded_rectangles = []

    table_finder = page.find_tables()

    for table_index, table in enumerate(
        table_finder.tables,
        start=1
    ):

        action = decisions.get(
            (
                filename,
                page_number,
                table_index,
            ),
            "REVIEW"
        )

        if action == "EXCLUDE_TABLE":

            table_rect = pymupdf.Rect(
                table.bbox
            )

            excluded_rectangles.append(
                table_rect
            )

    return excluded_rectangles


def extract_trusted_page_text(
    page,
    excluded_table_rectangles
):
    """
    Extract page text while excluding blocks
    that overlap bad-table regions.
    """

    trusted_blocks = []

    blocks = page.get_text("blocks")

    for block in blocks:

        x0, y0, x1, y1, text, *_ = block

        block_rect = pymupdf.Rect(
            x0,
            y0,
            x1,
            y1
        )

        # -----------------------------------
        # Check if block touches bad table
        # -----------------------------------

        inside_bad_table = any(
            rectangles_overlap(
                block_rect,
                table_rect
            )
            for table_rect
            in excluded_table_rectangles
        )

        if inside_bad_table:
            continue

        # -----------------------------------
        # Clean header/footer
        # -----------------------------------

        lines = text.splitlines()

        cleaned_lines = []

        for line in lines:

            normalized = normalize_line(line)

            if not normalized:
                continue

            if is_known_header(normalized):
                continue

            if is_page_footer(normalized):
                continue

            cleaned_lines.append(
                normalized
            )

        if cleaned_lines:

            trusted_blocks.append(
                "\n".join(cleaned_lines)
            )

    return "\n".join(trusted_blocks)


def remove_public_counsel_page_number(
    page,
    text
):
    """
    Public Counsel uses standalone numeric page footers.
    Remove only numbers physically located near bottom.
    """

    page_height = page.rect.height

    footer_start = page_height * 0.88

    footer_numbers = set()

    for block in page.get_text("blocks"):

        x0, y0, x1, y1, block_text, *_ = block

        normalized = normalize_line(
            block_text
        )

        if (
            y0 >= footer_start
            and re.fullmatch(
                r"\d+",
                normalized
            )
        ):

            footer_numbers.add(
                normalized
            )

    result_lines = []

    for line in text.splitlines():

        normalized = normalize_line(line)

        if normalized in footer_numbers:
            continue

        result_lines.append(line)

    return "\n".join(result_lines)


def process_pdf(
    pdf_path: Path,
    decisions: dict
):

    document = pymupdf.open(
        pdf_path
    )

    trusted_pages = []

    for page_number, page in enumerate(
        document,
        start=1
    ):

        excluded_tables = (
            get_excluded_table_rectangles(
                page=page,
                filename=pdf_path.name,
                page_number=page_number,
                decisions=decisions,
            )
        )

        trusted_text = (
            extract_trusted_page_text(
                page,
                excluded_tables
            )
        )

        if (
            pdf_path.name
            == "public_counsel_employee_handbook.pdf"
        ):

            trusted_text = (
                remove_public_counsel_page_number(
                    page,
                    trusted_text
                )
            )

        trusted_pages.append({
            "page": page_number,
            "text": trusted_text,
            "excluded_tables": len(
                excluded_tables
            ),
        })

    document.close()

    return trusted_pages


def save_trusted_document(
    pdf_path: Path,
    trusted_pages
):

    output_path = (
        TRUSTED_DATA_DIR
        / f"{pdf_path.stem}.txt"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for page in trusted_pages:

            file.write(
                f"\n===== PAGE "
                f"{page['page']} =====\n\n"
            )

            file.write(
                page["text"]
            )

            file.write("\n")

    return output_path


def main():

    TRUSTED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    decisions = (
        load_quality_decisions()
    )

    print("=" * 100)
    print("TRUSTED DATASET BUILDER")
    print("=" * 100)

    print(
        f"Table decisions loaded: "
        f"{len(decisions)}"
    )

    print()

    pdf_files = sorted(
        RAW_DATA_DIR.glob("*.pdf")
    )

    total_excluded_tables = 0

    for pdf_path in pdf_files:

        trusted_pages = (
            process_pdf(
                pdf_path,
                decisions
            )
        )

        excluded_count = sum(
            page["excluded_tables"]
            for page in trusted_pages
        )

        total_excluded_tables += (
            excluded_count
        )

        output_path = (
            save_trusted_document(
                pdf_path,
                trusted_pages
            )
        )

        print(
            f"{pdf_path.name}"
            f" -> {output_path.name}"
            f" | excluded tables: "
            f"{excluded_count}"
        )

    print()

    print("=" * 100)

    print(
        f"TOTAL EXCLUDED TABLES: "
        f"{total_excluded_tables}"
    )

    print(
        f"Trusted dataset saved to:"
    )

    print(
        TRUSTED_DATA_DIR
    )


if __name__ == "__main__":
    main()