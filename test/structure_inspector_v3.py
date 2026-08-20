from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"


# ============================================================
# ACME PATTERNS
# ============================================================

# Example:
# 1. Purpose
# 2. Paid Time Off
ACME_TOP_PATTERN = re.compile(
    r"^(\d+)\.\s+(.+)$"
)

# Example:
# 2.1 PTO Accrual Schedule
# 3.2 Permitted Uses
ACME_SUB_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)+)\s+(.+)$"
)


# ============================================================
# PUBLIC COUNSEL PATTERNS
# ============================================================

# I. INTRODUCTION
# II. GENERAL EMPLOYMENT INFORMATION
ROMAN_PATTERN = re.compile(
    r"^([IVXLCDM]+)\.\s+(.+)$",
    re.IGNORECASE
)

# A. Employment At-Will
# B. Equal Employment Opportunity
LETTER_PATTERN = re.compile(
    r"^([A-Z])\.\s+(.+)$"
)

# 1. Eligibility
# 2. Accrual
NUMBER_PATTERN = re.compile(
    r"^(\d+)\.\s+(.+)$"
)


def detect_document_family(file_path: Path) -> str:
    """
    Decide which structure parser should be used.
    """

    if file_path.name == "public_counsel_employee_handbook.txt":
        return "public_counsel"

    return "acme"


# ============================================================
# ACME PARSER
# ============================================================

def parse_acme_heading(
    line: str,
    current_top_section: int | None
):
    """
    Parse Acme-style headings.

    Examples:

    2. Paid Time Off
    2.1 PTO Accrual Schedule
    """

    line = line.strip()

    # -----------------------------
    # TOP LEVEL
    # -----------------------------

    top_match = ACME_TOP_PATTERN.match(line)

    if top_match:

        number = int(top_match.group(1))
        title = top_match.group(2).strip()

        # First section should normally be 1
        if current_top_section is None:

            if number == 1:

                return {
                    "section_id": str(number),
                    "title": title,
                    "level": 1,
                    "new_top_section": number,
                }

            return None

        # Main sections should move sequentially
        if number == current_top_section + 1:

            return {
                "section_id": str(number),
                "title": title,
                "level": 1,
                "new_top_section": number,
            }

        return None

    # -----------------------------
    # SUBSECTION
    # -----------------------------

    sub_match = ACME_SUB_PATTERN.match(line)

    if sub_match:

        number = sub_match.group(1)
        title = sub_match.group(2).strip()

        parts = number.split(".")

        first_number = int(parts[0])

        if (
            current_top_section is not None
            and first_number == current_top_section
        ):

            return {
                "section_id": number,
                "title": title,
                "level": len(parts),
                "new_top_section": current_top_section,
            }

    return None


# ============================================================
# PUBLIC COUNSEL PARSER
# ============================================================

def parse_public_counsel_heading(
    line: str,
    current_roman: str | None,
    current_letter: str | None,
    current_number: int | None,
):
    """
    Parse handbook hierarchy:

    I. INTRODUCTION
    A. The Organization
    1. Eligibility
    """

    line = line.strip()

    # -----------------------------
    # LEVEL 1 - Roman numerals
    # -----------------------------

    roman_match = ROMAN_PATTERN.match(line)

    if roman_match:

        roman = roman_match.group(1).upper()
        title = roman_match.group(2).strip()

        return {
            "section_id": roman,
            "title": title,
            "level": 1,
            "roman": roman,
            "letter": None,
            "number": None,
        }

    # -----------------------------
    # LEVEL 2 - Letters
    # -----------------------------

    letter_match = LETTER_PATTERN.match(line)

    if letter_match and current_roman is not None:

        letter = letter_match.group(1)
        title = letter_match.group(2).strip()

        return {
            "section_id": f"{current_roman}.{letter}",
            "title": title,
            "level": 2,
            "roman": current_roman,
            "letter": letter,
            "number": None,
        }

    # -----------------------------
    # LEVEL 3 - Numbers
    # -----------------------------

    number_match = NUMBER_PATTERN.match(line)

    if (
        number_match
        and current_roman is not None
        and current_letter is not None
    ):

        number = int(
            number_match.group(1)
        )

        title = (
            number_match.group(2)
            .strip()
        )

        # First numbered subsection
        if current_number is None:

            if number != 1:
                return None

        else:

            # Must continue logically:
            # 1 -> 2 -> 3
            if number != current_number + 1:
                return None

        return {
            "section_id": (
                f"{current_roman}."
                f"{current_letter}."
                f"{number}"
            ),
            "title": title,
            "level": 3,
            "roman": current_roman,
            "letter": current_letter,
            "number": number,
        }

    return None


# ============================================================
# INSPECT ACME
# ============================================================

def inspect_acme(file_path: Path):

    lines = file_path.read_text(
        encoding="utf-8"
    ).splitlines()

    current_top_section = None

    sections = []

    for line_number, line in enumerate(
        lines,
        start=1
    ):

        result = parse_acme_heading(
            line,
            current_top_section
        )

        if result is None:
            continue

        current_top_section = (
            result["new_top_section"]
        )

        sections.append({
            "line": line_number,
            "section_id": result["section_id"],
            "title": result["title"],
            "level": result["level"],
        })

    return sections


# ============================================================
# INSPECT PUBLIC COUNSEL
# ============================================================

def inspect_public_counsel(
    file_path: Path
):

    lines = file_path.read_text(
        encoding="utf-8"
    ).splitlines()

    current_roman = None
    current_letter = None
    current_number = None

    sections = []

    for line_number, line in enumerate(
        lines,
        start=1
    ):

        result = (
            parse_public_counsel_heading(
                line,
                current_roman,
                current_letter,
                current_number,
            )
        )

        if result is None:
            continue

        current_roman = result["roman"]
        current_letter = result["letter"]
        current_number = result["number"]

        sections.append({
            "line": line_number,
            "section_id": result["section_id"],
            "title": result["title"],
            "level": result["level"],
        })

    return sections


# ============================================================
# MAIN INSPECTOR
# ============================================================

def inspect_document(
    file_path: Path
):

    family = detect_document_family(
        file_path
    )

    print("=" * 100)
    print(f"FILE: {file_path.name}")
    print(f"STRUCTURE FAMILY: {family}")
    print("=" * 100)

    if family == "acme":

        sections = inspect_acme(
            file_path
        )

    else:

        sections = (
            inspect_public_counsel(
                file_path
            )
        )

    for index, section in enumerate(
        sections,
        start=1
    ):

        print(
            f"{index:>3} | "
            f"Line {section['line']:>4} | "
            f"Level {section['level']} | "
            f"{section['section_id']} | "
            f"{section['title']}"
        )

    print()

    print(
        f"TOTAL VALID SECTIONS: "
        f"{len(sections)}"
    )

    print()


def main():

    txt_files = sorted(
        TRUSTED_DIR.glob("*.txt")
    )

    print("=" * 100)
    print("DOCUMENT STRUCTURE INSPECTOR V3")
    print("=" * 100)

    print(
        f"Trusted files found: "
        f"{len(txt_files)}"
    )

    print()

    for file_path in txt_files:

        inspect_document(
            file_path
        )


if __name__ == "__main__":
    main()