from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"


SECTION_PATTERN = re.compile(
    r"^\d+(?:\.\d+)*\.?\s+.+$"
)


def is_section_heading(line: str) -> bool:
    """
    Detect headings such as:

    1. Purpose
    2. Paid Time Off
    2.1 PTO Accrual Schedule
    3.2 Notification Requirements
    """

    line = line.strip()

    if not line:
        return False

    return bool(
        SECTION_PATTERN.match(line)
    )


def inspect_sections(file_path: Path):

    text = file_path.read_text(
        encoding="utf-8"
    )

    lines = text.splitlines()

    print("=" * 100)
    print(f"FILE: {file_path.name}")
    print("=" * 100)

    section_count = 0

    for line_number, line in enumerate(
        lines,
        start=1
    ):

        cleaned = line.strip()

        if is_section_heading(cleaned):

            section_count += 1

            print(
                f"{section_count:>3} | "
                f"Line {line_number:>4} | "
                f"{cleaned}"
            )

    print()
    print(
        f"TOTAL SECTIONS DETECTED: "
        f"{section_count}"
    )

    print()


def main():

    txt_files = sorted(
        TRUSTED_DIR.glob("*.txt")
    )

    print("=" * 100)
    print("SECTION STRUCTURE INSPECTOR")
    print("=" * 100)

    print(
        f"Trusted files found: "
        f"{len(txt_files)}"
    )

    print()

    for file_path in txt_files:

        inspect_sections(
            file_path
        )


if __name__ == "__main__":
    main()