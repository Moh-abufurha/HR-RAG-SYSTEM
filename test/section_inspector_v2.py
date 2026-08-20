from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"


HEADING_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)\.?\s+(.+)$"
)


def parse_heading_candidate(line: str):
    """
    Example:

    2. Paid Time Off
        -> number = "2"
        -> title  = "Paid Time Off"

    2.1 PTO Accrual Schedule
        -> number = "2.1"
        -> title  = "PTO Accrual Schedule"
    """

    line = line.strip()

    match = HEADING_PATTERN.match(line)

    if not match:
        return None

    number = match.group(1)
    title = match.group(2).strip()

    return number, title


def numbering_level(number: str) -> int:
    """
    2       -> level 1
    2.1     -> level 2
    2.1.3   -> level 3
    """

    return len(number.split("."))


def looks_like_sentence(title: str) -> bool:
    """
    Long instructional / sentence-like text is
    less likely to be a section heading.
    """

    if title.endswith("."):
        return True

    if len(title.split()) > 12:
        return True

    return False


def is_valid_heading(
    line: str,
    current_top_section: int | None
):
    candidate = parse_heading_candidate(line)

    if candidate is None:
        return False, current_top_section

    number, title = candidate

    # -----------------------------------------
    # Rule 1: sentence-like text
    # -----------------------------------------

    if looks_like_sentence(title):
        return False, current_top_section

    level = numbering_level(number)

    # -----------------------------------------
    # Rule 2: top-level heading
    # -----------------------------------------

    if level == 1:

        section_number = int(number)

        # First heading in document
        if current_top_section is None:

            if section_number == 1:
                return True, section_number

            return False, current_top_section

        # Expected next top-level section
        if section_number == current_top_section + 1:
            return True, section_number

        # Prevent list items such as:
        # 1. Log in
        # 2. Submit form
        # appearing inside section 9.
        return False, current_top_section

    # -----------------------------------------
    # Rule 3: subsection
    # -----------------------------------------

    first_number = int(
        number.split(".")[0]
    )

    if (
        current_top_section is not None
        and first_number == current_top_section
    ):
        return True, current_top_section

    return False, current_top_section


def inspect_sections(file_path: Path):

    text = file_path.read_text(
        encoding="utf-8"
    )

    lines = text.splitlines()

    print("=" * 100)
    print(f"FILE: {file_path.name}")
    print("=" * 100)

    section_count = 0

    current_top_section = None

    for line_number, line in enumerate(
        lines,
        start=1
    ):

        cleaned = line.strip()

        if not cleaned:
            continue

        valid, current_top_section = (
            is_valid_heading(
                cleaned,
                current_top_section
            )
        )

        if valid:

            section_count += 1

            print(
                f"{section_count:>3} | "
                f"Line {line_number:>4} | "
                f"{cleaned}"
            )

    print()

    print(
        f"TOTAL VALID SECTIONS: "
        f"{section_count}"
    )

    print()


def main():

    txt_files = sorted(
        TRUSTED_DIR.glob("*.txt")
    )

    print("=" * 100)
    print("SECTION STRUCTURE INSPECTOR V2")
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