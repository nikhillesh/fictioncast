"""Stage 2 — Text Cleaning & Structuring.

Reads the raw ingested text, cleans it (removes page numbers, normalises
Unicode, collapses whitespace), then splits it into a structured
``Book`` → ``Chapter`` → ``Paragraph`` hierarchy and persists the result
as ``structured.json``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from fictioncast.models import Book, Chapter, Paragraph
from fictioncast.utils.file_io import write_json
from fictioncast.utils.logging import (
    print_info,
    print_success,
    print_warning,
)

# ---------------------------------------------------------------------------
# Chapter-marker regex  (matches  === CHAPTER: <title> ===)
# ---------------------------------------------------------------------------
_CHAPTER_RE = re.compile(r"^===\s*CHAPTER:\s*(.+?)\s*===$", re.MULTILINE)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_parse(project_dir: Path) -> Path:
    """Run the parse stage for a single book.

    1. Reads ``stage_1_ingest/raw_text.txt``.
    2. Cleans the text.
    3. Structures it into a :class:`Book` object.
    4. Writes ``stage_2_parse/structured.json``.

    Args:
        project_dir: Root folder for this book's project.

    Returns:
        Path to the generated ``structured.json``.

    Raises:
        FileNotFoundError: If raw_text.txt is missing.
    """
    raw_path = project_dir / "stage_1_ingest" / "raw_text.txt"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Stage 1 output not found at {raw_path}. Run ingest first."
        )

    raw_text = raw_path.read_text(encoding="utf-8")
    print_info(f"Read {len(raw_text):,} characters from [bold]raw_text.txt[/bold]")

    # --- Clean ---
    cleaned = clean_text(raw_text)
    print_info(
        f"Cleaned text: {len(cleaned):,} characters "
        f"({len(raw_text) - len(cleaned):,} removed)"
    )

    # --- Detect source format from project directory ---
    source_format = _detect_source_format(project_dir)
    source_file = _detect_source_file(project_dir)

    # --- Structure ---
    book = structure_text(cleaned, source_format, source_file)
    total_paragraphs = sum(len(ch.paragraphs) for ch in book.chapters)
    print_info(
        f"Structured into {len(book.chapters)} chapter(s), "
        f"{total_paragraphs:,} paragraph(s), "
        f"{book.total_words:,} words"
    )

    # --- Persist ---
    output_dir = project_dir / "stage_2_parse"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "structured.json"
    write_json(output_path, book.to_dict())

    print_success(
        f"Structured book written to [bold]{output_path.name}[/bold] "
        f"({output_path.stat().st_size / 1024:.1f} KB)"
    )
    return output_path


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Apply a sequence of cleaning transformations to raw extracted text.

    Steps:
        1. Remove lines that consist solely of digits (page numbers).
        2. Remove common short repeated lines (running headers/footers).
        3. Normalise Unicode punctuation.
        4. Strip leading/trailing whitespace per line.
        5. Collapse runs of 3+ blank lines down to 2.

    Args:
        text: Raw text from the ingestion stage.

    Returns:
        Cleaned text.
    """
    lines = text.splitlines()

    # Step 1 — strip page-number lines
    lines = [ln for ln in lines if not re.fullmatch(r"\s*\d+\s*", ln)]

    # Step 2 — detect and remove running headers/footers
    lines = _remove_repeated_short_lines(lines)

    # Step 3 — normalise Unicode
    joined = "\n".join(lines)
    joined = _normalise_unicode(joined)

    # Step 4 — strip per-line whitespace
    lines = [ln.strip() for ln in joined.splitlines()]

    # Step 5 — collapse excessive blank lines
    cleaned = _collapse_blank_lines("\n".join(lines), max_consecutive=2)

    return cleaned


def _normalise_unicode(text: str) -> str:
    """Replace smart quotes and normalise whitespace.

    - ``\\u2018`` / ``\\u2019`` (single smart quotes) → ``'``
    - ``\\u201c`` / ``\\u201d`` (double smart quotes) are **kept** because
      they are used for dialogue detection in structuring.
    - ``\\u2014`` (em-dash) is **kept**.
    - Non-breaking spaces → regular spaces.
    """
    replacements: dict[str, str] = {
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u00a0": " ",   # non-breaking space
        "\u2002": " ",   # en space
        "\u2003": " ",   # em space
        "\u200b": "",    # zero-width space
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _remove_repeated_short_lines(
    lines: list[str],
    *,
    max_len: int = 80,
    min_occurrences: int = 4,
) -> list[str]:
    """Remove short lines that appear suspiciously often (headers/footers)."""
    counter: Counter[str] = Counter()
    for ln in lines:
        stripped = ln.strip()
        if stripped and len(stripped) <= max_len:
            counter[stripped] += 1

    repeated: set[str] = set()
    for text, count in counter.items():
        if count >= min_occurrences and not text.startswith("=== CHAPTER:"):
            repeated.add(text)

    if repeated:
        removed_count = sum(1 for ln in lines if ln.strip() in repeated)
        if removed_count:
            sample = next(iter(repeated))
            print_info(
                f"Removing {removed_count} repeated header/footer lines "
                f"(e.g. '{sample[:40]}…')"
            )

    return [ln for ln in lines if ln.strip() not in repeated]


def _collapse_blank_lines(text: str, *, max_consecutive: int = 2) -> str:
    """Collapse runs of blank lines to at most *max_consecutive*."""
    blank_run = "\n" * (max_consecutive + 1)
    replacement = "\n" * max_consecutive
    while blank_run in text:
        text = text.replace(blank_run, replacement)
    return text


# ---------------------------------------------------------------------------
# Text structuring
# ---------------------------------------------------------------------------

# Characters that signal dialogue at the start of a paragraph
_DIALOGUE_STARTERS: set[str] = {'"', "'", "\u201c", "\u2014"}


def structure_text(
    cleaned_text: str,
    source_format: str,
    source_file: str,
) -> Book:
    """Convert cleaned text into a structured :class:`Book` object.

    Chapters are delimited by ``=== CHAPTER: <title> ===`` markers
    inserted during ingestion.  If no markers are found the entire text
    becomes a single chapter titled *"Chapter 1"*.

    Args:
        cleaned_text: Cleaned full text of the book.
        source_format: Original file extension (e.g. ``"pdf"``).
        source_file: Original filename (used to derive book title).

    Returns:
        A fully populated :class:`Book` instance.
    """
    # Derive a human-friendly title from the filename
    title = Path(source_file).stem.replace("_", " ").replace("-", " ").title()

    # Split on chapter markers
    splits = _CHAPTER_RE.split(cleaned_text)

    chapters: list[Chapter] = []

    if len(splits) <= 1:
        # No chapter markers found — treat everything as one chapter
        print_warning("No chapter markers detected — treating entire text as one chapter.")
        paragraphs = _split_paragraphs(cleaned_text)
        chapters.append(
            Chapter(
                index=0,
                title="Chapter 1",
                paragraphs=paragraphs,
            )
        )
    else:
        # splits alternates:  [pre-text, title1, body1, title2, body2, …]
        preamble = splits[0].strip()
        if preamble:
            paragraphs = _split_paragraphs(preamble)
            if paragraphs:
                chapters.append(
                    Chapter(
                        index=0,
                        title="Preamble",
                        paragraphs=paragraphs,
                    )
                )

        # Process title/body pairs
        for i in range(1, len(splits), 2):
            ch_title = splits[i].strip()
            ch_body = splits[i + 1].strip() if (i + 1) < len(splits) else ""
            if not ch_body:
                continue

            paragraphs = _split_paragraphs(ch_body)
            if not paragraphs:
                continue

            chapters.append(
                Chapter(
                    index=len(chapters),
                    title=ch_title,
                    paragraphs=paragraphs,
                )
            )

    return Book(
        title=title,
        author="Unknown",
        source_format=source_format,
        source_file=source_file,
        chapters=chapters,
    )


def _split_paragraphs(text: str) -> list[Paragraph]:
    """Split *text* into :class:`Paragraph` objects on double newlines."""
    raw_paragraphs = re.split(r"\n\s*\n", text)
    result: list[Paragraph] = []
    for raw in raw_paragraphs:
        content = raw.strip()
        if not content:
            continue
        is_dialogue = content[0] in _DIALOGUE_STARTERS if content else False
        result.append(
            Paragraph(
                text=content,
                is_dialogue=is_dialogue,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Helpers — source detection from project directory
# ---------------------------------------------------------------------------


def _detect_source_format(project_dir: Path) -> str:
    """Best-effort detection of the original source format."""
    source_dir = project_dir / "source"
    if source_dir.is_dir():
        for child in source_dir.iterdir():
            if child.suffix.lower() in {".pdf", ".epub", ".txt"}:
                return child.suffix.lower().lstrip(".")
    return "unknown"


def _detect_source_file(project_dir: Path) -> str:
    """Return the name of the first ebook file found in ``source/``."""
    source_dir = project_dir / "source"
    if source_dir.is_dir():
        for child in source_dir.iterdir():
            if child.suffix.lower() in {".pdf", ".epub", ".txt"}:
                return child.name
    return project_dir.name
