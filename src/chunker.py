from pathlib import Path
import json
import re

from acme_section_extractor import (
    extract_pdf_headings,
    parse_trusted_pages as parse_acme_pages,
    build_document_lines as build_acme_lines,
    locate_headings,
    build_sections as build_acme_sections,
)

from public_counsel_toc_extractor import (
    extract_toc,
)

from public_counsel_section_extractor import (
    parse_trusted_pages as parse_public_pages,
    build_document_lines as build_public_lines,
    locate_toc_sections,
    build_sections as build_public_sections,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRUSTED_DIR = PROJECT_ROOT / "data" / "trusted"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "chunks"
)

PUBLIC_COUNSEL_FILE = (
    "public_counsel_employee_handbook.pdf"
)


# ============================================================
# CHUNK SETTINGS
# ============================================================

MAX_WORDS = 800

# Approximate overlap target.
# Actual overlap is paragraph/sentence-aware.
OVERLAP_WORDS = 80

# Only for reporting.
SMALL_CHUNK_WORDS = 30


# ============================================================
# BASIC HELPERS
# ============================================================

def normalize(text: str) -> str:
    return " ".join(
        text.strip().split()
    )


def word_count(text: str) -> int:
    return len(
        text.split()
    )


# ============================================================
# PARAGRAPH / SENTENCE SPLITTING
# ============================================================

def split_into_paragraphs(
    text: str
):
    """
    Preserve semantic paragraph boundaries
    whenever possible.
    """

    raw_parts = re.split(
        r"\n\s*\n+",
        text.strip()
    )

    paragraphs = []

    for part in raw_parts:

        cleaned = part.strip()

        if cleaned:
            paragraphs.append(
                cleaned
            )

    # Some trusted text contains one logical
    # paragraph per line rather than blank-line blocks.
    # If we only got one huge paragraph, fallback
    # to non-empty lines.
    if (
        len(paragraphs) == 1
        and word_count(
            paragraphs[0]
        ) > MAX_WORDS
    ):

        lines = [
            line.strip()
            for line
            in text.splitlines()
            if line.strip()
        ]

        if len(lines) > 1:
            return lines

    return paragraphs


def split_into_sentences(
    text: str
):
    """
    Lightweight sentence splitter.

    Used only when one paragraph itself
    exceeds MAX_WORDS.
    """

    text = normalize(
        text
    )

    parts = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    sentences = [
        part.strip()
        for part in parts
        if part.strip()
    ]

    if not sentences:
        return [text]

    return sentences


# ============================================================
# HARD FALLBACK
# ============================================================

def hard_split_words(
    text: str,
    max_words: int
):
    """
    Final safety fallback.

    Only used when a single sentence itself
    exceeds MAX_WORDS.
    """

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + max_words,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        ).strip()

        if chunk:
            chunks.append(
                chunk
            )

        start = end

    return chunks


# ============================================================
# NORMALIZE SEMANTIC UNITS
# ============================================================

def build_semantic_units(
    text: str
):
    """
    Convert section text into units that are
    safe to combine into chunks.

    Priority:
    paragraph
    -> sentence
    -> hard word split
    """

    paragraphs = (
        split_into_paragraphs(
            text
        )
    )

    units = []

    for paragraph in paragraphs:

        paragraph_words = (
            word_count(
                paragraph
            )
        )

        # Paragraph already fits
        if paragraph_words <= MAX_WORDS:

            units.append(
                paragraph
            )

            continue

        # Paragraph too large:
        # split by sentence
        sentences = (
            split_into_sentences(
                paragraph
            )
        )

        for sentence in sentences:

            sentence_words = (
                word_count(
                    sentence
                )
            )

            if (
                sentence_words
                <= MAX_WORDS
            ):

                units.append(
                    sentence
                )

            else:

                # Extremely long sentence
                # safety fallback
                units.extend(
                    hard_split_words(
                        sentence,
                        MAX_WORDS
                    )
                )

    return units


# ============================================================
# OVERLAP
# ============================================================

def build_overlap_units(
    previous_units,
    overlap_words
):
    """
    Take whole previous semantic units from
    the end until overlap target is reached.

    This avoids cutting overlap mid-sentence.
    """

    overlap = []

    total_words = 0

    for unit in reversed(
        previous_units
    ):

        unit_words = (
            word_count(
                unit
            )
        )

        # Avoid making overlap excessively large.
        if (
            overlap
            and total_words + unit_words
            > overlap_words * 1.5
        ):
            break

        overlap.insert(
            0,
            unit
        )

        total_words += (
            unit_words
        )

        if (
            total_words
            >= overlap_words
        ):
            break

    return overlap


# ============================================================
# SPLIT LARGE SECTION
# ============================================================

def split_large_section(
    text: str,
    max_words: int = MAX_WORDS,
    overlap_words: int = OVERLAP_WORDS,
):
    """
    Semantic split inside one section.

    Rules:
    - Never crosses section boundaries.
    - Prefer paragraph boundaries.
    - Then sentence boundaries.
    - Hard word split only as final fallback.
    - Overlap uses complete semantic units.
    """

    if (
        word_count(text)
        <= max_words
    ):
        return [text.strip()]

    units = (
        build_semantic_units(
            text
        )
    )

    chunks = []

    current_units = []
    current_words = 0

    previous_chunk_units = []

    for unit in units:

        unit_words = (
            word_count(
                unit
            )
        )

        # Add unit if it fits
        if (
            current_units
            and current_words + unit_words
            > max_words
        ):

            # Finalize current chunk
            chunk_text = "\n".join(
                current_units
            ).strip()

            if chunk_text:
                chunks.append(
                    chunk_text
                )

            previous_chunk_units = (
                current_units.copy()
            )

            # Prepare semantic overlap
            overlap_units = (
                build_overlap_units(
                    previous_chunk_units,
                    overlap_words
                )
            )

            current_units = (
                overlap_units.copy()
            )

            current_words = sum(
                word_count(item)
                for item
                in current_units
            )

            # If overlap + new unit exceeds
            # max size, shrink overlap.
            while (
                current_units
                and current_words
                + unit_words
                > max_words
            ):

                removed = (
                    current_units.pop(0)
                )

                current_words -= (
                    word_count(
                        removed
                    )
                )

        current_units.append(
            unit
        )

        current_words += (
            unit_words
        )

    # Final chunk
    if current_units:

        final_chunk = "\n".join(
            current_units
        ).strip()

        if final_chunk:
            chunks.append(
                final_chunk
            )

    return chunks


# ============================================================
# SECTION -> CHUNKS
# ============================================================

def section_to_chunks(
    section,
    source
):
    """
    Convert one structured section
    into final chunk objects.
    """

    text = (
        section["text"]
        .strip()
    )

    # Empty parent sections or intentionally
    # excluded table-only sections.
    if not text:
        return []

    section_words = (
        word_count(
            text
        )
    )

    # FIX:
    # Split directly based on MAX_WORDS.
    if section_words <= MAX_WORDS:

        chunk_texts = [
            text
        ]

    else:

        chunk_texts = (
            split_large_section(
                text
            )
        )

    total_chunks = len(
        chunk_texts
    )

    chunks = []

    for index, chunk_text in enumerate(
        chunk_texts,
        start=1
    ):

        chunks.append({
            "chunk_id": (
                f"{Path(source).stem}"
                f"__"
                f"{section['section_id']}"
                f"__"
                f"{index}"
            ),

            "source":
                source,

            "section_id":
                section[
                    "section_id"
                ],

            "section_title":
                section[
                    "title"
                ],

            "section_level":
                section[
                    "level"
                ],

            "page_start":
                section.get(
                    "page_start"
                ),

            "page_end":
                section.get(
                    "page_end"
                ),

            "chunk_index":
                index,

            "chunks_in_section":
                total_chunks,

            "word_count":
                word_count(
                    chunk_text
                ),

            "char_count":
                len(
                    chunk_text
                ),

            "text":
                chunk_text,
        })

    return chunks


# ============================================================
# LOAD ACME SECTIONS
# ============================================================

def load_acme_sections(
    pdf_path: Path
):

    trusted_path = (
        TRUSTED_DIR
        / (
            pdf_path.stem
            + ".txt"
        )
    )

    pdf_headings = (
        extract_pdf_headings(
            pdf_path
        )
    )

    pages = (
        parse_acme_pages(
            trusted_path
        )
    )

    document_lines = (
        build_acme_lines(
            pages
        )
    )

    located_headings = (
        locate_headings(
            document_lines,
            pdf_headings
        )
    )

    sections = (
        build_acme_sections(
            document_lines,
            located_headings
        )
    )

    return sections


# ============================================================
# LOAD PUBLIC COUNSEL SECTIONS
# ============================================================

def load_public_counsel_sections():

    toc_sections = (
        extract_toc()
    )

    pages = (
        parse_public_pages()
    )

    document_lines = (
        build_public_lines(
            pages
        )
    )

    located_sections = (
        locate_toc_sections(
            document_lines,
            toc_sections
        )
    )

    sections = (
        build_public_sections(
            document_lines,
            located_sections
        )
    )

    return sections


# ============================================================
# BUILD ALL CHUNKS
# ============================================================

def build_all_chunks():

    all_chunks = []

    pdf_files = sorted(
        RAW_DIR.glob(
            "*.pdf"
        )
    )

    for pdf_path in pdf_files:

        print(
            f"Processing: "
            f"{pdf_path.name}"
        )

        if (
            pdf_path.name
            == PUBLIC_COUNSEL_FILE
        ):

            sections = (
                load_public_counsel_sections()
            )

        else:

            sections = (
                load_acme_sections(
                    pdf_path
                )
            )

        document_chunks = []

        for section in sections:

            chunks = (
                section_to_chunks(
                    section,
                    pdf_path.name
                )
            )

            document_chunks.extend(
                chunks
            )

        print(
            f"  Sections : "
            f"{len(sections)}"
        )

        print(
            f"  Chunks   : "
            f"{len(document_chunks)}"
        )

        all_chunks.extend(
            document_chunks
        )

    return all_chunks


# ============================================================
# SAVE
# ============================================================

def save_chunks(
    chunks
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / "chunks.jsonl"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                )
            )

            file.write(
                "\n"
            )

    return output_path


# ============================================================
# REPORT
# ============================================================

def print_report(
    chunks
):

    print()
    print("=" * 100)
    print(
        "CHUNKING REPORT"
    )
    print("=" * 100)

    print(
        f"Total chunks : "
        f"{len(chunks)}"
    )

    if not chunks:
        return

    word_counts = [
        chunk[
            "word_count"
        ]
        for chunk
        in chunks
    ]

    char_counts = [
        chunk[
            "char_count"
        ]
        for chunk
        in chunks
    ]

    avg_words = (
        sum(word_counts)
        / len(word_counts)
    )

    print(
        f"Min words    : "
        f"{min(word_counts)}"
    )

    print(
        f"Max words    : "
        f"{max(word_counts)}"
    )

    print(
        f"Avg words    : "
        f"{avg_words:.2f}"
    )

    print(
        f"Min chars    : "
        f"{min(char_counts)}"
    )

    print(
        f"Max chars    : "
        f"{max(char_counts)}"
    )

    # --------------------------------------------------------
    # Safety validation
    # --------------------------------------------------------

    oversized = [
        chunk
        for chunk
        in chunks
        if chunk["word_count"]
        > MAX_WORDS
    ]

    small_chunks = [
        chunk
        for chunk
        in chunks
        if chunk["word_count"]
        < SMALL_CHUNK_WORDS
    ]

    print()

    print(
        f"Oversized chunks (> {MAX_WORDS}) : "
        f"{len(oversized)}"
    )

    print(
        f"Small chunks (< {SMALL_CHUNK_WORDS}) : "
        f"{len(small_chunks)}"
    )

    # --------------------------------------------------------
    # Largest
    # --------------------------------------------------------

    print()

    print(
        "LARGEST CHUNKS"
    )

    print("-" * 100)

    largest = sorted(
        chunks,
        key=lambda item:
            item["word_count"],
        reverse=True
    )[:10]

    for item in largest:

        print(
            f"{item['chunk_id']:<60} | "
            f"{item['word_count']:>4} words | "
            f"{item['section_title']}"
        )

    # --------------------------------------------------------
    # Small chunks
    # --------------------------------------------------------

    if small_chunks:

        print()

        print(
            "SMALL CHUNKS"
        )

        print("-" * 100)

        for item in sorted(
            small_chunks,
            key=lambda x:
                x["word_count"]
        )[:30]:

            print(
                f"{item['chunk_id']:<60} | "
                f"{item['word_count']:>4} words | "
                f"{item['section_title']}"
            )

    # --------------------------------------------------------
    # Final validation status
    # --------------------------------------------------------

    print()

    if oversized:

        print(
            "STATUS: CHUNKING NEEDS REVIEW"
        )

    else:

        print(
            "STATUS: BASIC CHUNK SIZE VALIDATION PASSED"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 100)
    print(
        "SECTION-AWARE SEMANTIC CHUNKER"
    )
    print("=" * 100)

    print(
        f"MAX_WORDS     : "
        f"{MAX_WORDS}"
    )

    print(
        f"OVERLAP_WORDS : "
        f"{OVERLAP_WORDS}"
    )

    print(
        f"SMALL_CHUNK   : "
        f"{SMALL_CHUNK_WORDS}"
    )

    print()

    chunks = (
        build_all_chunks()
    )

    output_path = (
        save_chunks(
            chunks
        )
    )

    print_report(
        chunks
    )

    print()

    print(
        "Chunks saved to:"
    )

    print(
        output_path
    )


if __name__ == "__main__":
    main()