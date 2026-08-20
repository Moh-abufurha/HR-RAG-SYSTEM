from pathlib import Path
import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_tables(pdf_path: Path):
    document = pymupdf.open(pdf_path)

    print("=" * 100)
    print(f"FILE: {pdf_path.name}")
    print("=" * 100)

    total_tables = 0

    for page_number, page in enumerate(document, start=1):

        tables = page.find_tables()

        if not tables.tables:
            continue

        print(f"\nPAGE {page_number}")
        print("-" * 100)

        print(f"Tables found: {len(tables.tables)}")

        for table_index, table in enumerate(tables.tables, start=1):
            total_tables += 1

            extracted_table = table.extract()

            print(f"\nTABLE {table_index}")
            print("-" * 100)

            if not extracted_table:
                print("Table detected but no data extracted.")
                continue

            rows = len(extracted_table)

            columns = max(
                len(row)
                for row in extracted_table
                if row is not None
            )

            print(f"Rows: {rows}")
            print(f"Columns: {columns}")
            print()

            for row_number, row in enumerate(extracted_table, start=1):

                print(f"Row {row_number}:")

                if row is None:
                    print("  <EMPTY ROW>")
                    continue

                for column_number, cell in enumerate(row, start=1):

                    if cell is None:
                        cell = ""

                    cleaned_cell = " ".join(cell.split())

                    print(
                        f"  Column {column_number}: "
                        f"{repr(cleaned_cell)}"
                    )

                print()

    print(f"\nTOTAL TABLES FOUND: {total_tables}")
    print()

    document.close()


def main():
    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    print("=" * 100)
    print("TABLE EXTRACTION INSPECTOR")
    print("=" * 100)

    print(f"PDF files found: {len(pdf_files)}")
    print()

    for pdf_path in pdf_files:
        inspect_tables(pdf_path)


if __name__ == "__main__":
    main()