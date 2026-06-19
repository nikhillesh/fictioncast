"""Stage 1 — Ebook Ingestion.

Detects the source format (PDF, EPUB, or TXT), extracts raw text with
chapter markers, and writes it to ``stage_1_ingest/raw_text.txt``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from fictioncast.utils.logging import (
    print_info,
    print_success,
    print_warning,
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".epub", ".txt"}


def run_ingest(project_dir: Path, source_path: Path) -> Path:
    """Run the ingestion stage for a single book.

    Args:
        project_dir: Root folder for this book's project
            (e.g. ``projects/my_book/``).
        source_path: Path to the source ebook file.

    Returns:
        Path to the generated ``raw_text.txt``.

    Raises:
        FileNotFoundError: If *source_path* does not exist.
        ValueError: If the file extension is unsupported.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    print_info(f"Source file: [bold]{source_path.name}[/bold]")
    print_info(f"Detected format: [bold]{ext.lstrip('.').upper()}[/bold]")

    # Dispatch to the correct extractor
    extractors = {
        ".pdf": extract_pdf,
        ".epub": extract_epub,
        ".txt": extract_txt,
    }
    raw_text: str = extractors[ext](source_path)

    if not raw_text.strip():
        print_warning("Extraction produced empty text — the source may be image-only or DRM-protected.")

    # Persist output
    output_dir = project_dir / "stage_1_ingest"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "raw_text.txt"
    output_path.write_text(raw_text, encoding="utf-8")

    char_count = len(raw_text)
    word_count = len(raw_text.split())
    print_success(
        f"Ingestion complete — {word_count:,} words ({char_count:,} chars) "
        f"written to [bold]{output_path.name}[/bold]"
    )
    return output_path


# ---------------------------------------------------------------------------
# PDF Extraction
# ---------------------------------------------------------------------------

def extract_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF with heuristic chapter heading detection.

    Uses a two-pass approach:
      1. Analyse font sizes across all pages to find the most common (body)
         font size.
      2. Extract text page-by-page.  Spans whose font size exceeds 1.2×
         the body size are treated as chapter headings and prefixed with a
         ``=== CHAPTER: … ===`` marker.

    Args:
        pdf_path: Path to the ``.pdf`` file.

    Returns:
        The full extracted text as a single string.
    """
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    total_pages = len(doc)
    print_info(f"PDF has {total_pages} page(s)")

    # --- Pass 1: determine body font size ---
    font_size_counter: Counter[float] = Counter()
    for page in doc:
        blocks = page.get_text("dict").get("blocks", [])
        for block in blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        font_size_counter[round(span["size"], 1)] += len(text)

    if not font_size_counter:
        print_warning("No text spans found in PDF — the file may be image-only.")
        doc.close()
        return ""

    body_font_size: float = font_size_counter.most_common(1)[0][0]
    heading_threshold: float = body_font_size * 1.2
    print_info(f"Body font size: {body_font_size:.1f}pt — heading threshold: {heading_threshold:.1f}pt")

    # --- Pass 2: extract text ---
    parts: list[str] = []
    for page_idx, page in enumerate(doc):
        if (page_idx + 1) % 50 == 0 or page_idx == 0:
            print_info(f"Extracting page {page_idx + 1}/{total_pages}...")

        blocks = page.get_text("dict").get("blocks", [])
        for block in blocks:
            block_lines: list[str] = []
            for line in block.get("lines", []):
                line_fragments: list[str] = []
                is_heading = False
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if not text.strip():
                        continue
                    if span["size"] >= heading_threshold:
                        is_heading = True
                    line_fragments.append(text)

                full_line = "".join(line_fragments).strip()
                if not full_line:
                    continue

                if is_heading:
                    block_lines.append(f"\n\n=== CHAPTER: {full_line} ===\n\n")
                else:
                    block_lines.append(full_line)

            if block_lines:
                parts.append("\n".join(block_lines))

        # Separate pages with a blank line
        parts.append("")

    doc.close()
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# EPUB Extraction
# ---------------------------------------------------------------------------

def extract_epub(epub_path: Path) -> str:
    """Extract text from an EPUB, preserving chapter headings.

    Heading tags (``<h1>``, ``<h2>``, ``<h3>``) are formatted as
    ``=== CHAPTER: <text> ===`` markers.  Body text is extracted with
    paragraph separation.

    Args:
        epub_path: Path to the ``.epub`` file.

    Returns:
        The full extracted text as a single string.
    """
    import ebooklib
    from ebooklib import epub
    from bs4 import BeautifulSoup

    book = epub.read_epub(str(epub_path))
    items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    print_info(f"EPUB contains {len(items)} document section(s)")

    parts: list[str] = []
    for item_idx, item in enumerate(items):
        if (item_idx + 1) % 20 == 0 or item_idx == 0:
            print_info(f"Extracting section {item_idx + 1}/{len(items)}...")

        html_content = item.get_content()
        soup = BeautifulSoup(html_content, "lxml")

        # Mark headings before extracting plain text
        for tag in soup.find_all(["h1", "h2", "h3"]):
            heading_text = tag.get_text(strip=True)
            if heading_text:
                tag.replace_with(f"\n\n=== CHAPTER: {heading_text} ===\n\n")

        body = soup.find("body")
        if body:
            text = body.get_text(separator="\n")
        else:
            text = soup.get_text(separator="\n")

        text = text.strip()
        if text:
            parts.append(text)

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# TXT Extraction
# ---------------------------------------------------------------------------

# Patterns for detecting chapter-like lines in plain text
_CHAPTER_PATTERNS: list[re.Pattern[str]] = [
    # "Chapter 1", "CHAPTER IV", "Chapter One", etc.
    re.compile(
        r"^\s*(chapter|prologue|epilogue|part)"
        r"(\s+(\d+|[IVXLCDM]+|one|two|three|four|five|six|seven|eight|nine|ten"
        r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
        r"|nineteen|twenty|thirty|forty|fifty))?[\s.:—-]*$",
        re.IGNORECASE,
    ),
    # Lines starting with Roman numerals alone: "I", "II", "III", "IV" …
    re.compile(r"^\s*[IVXLCDM]+\.?\s*$"),
]


def _is_chapter_line(line: str) -> bool:
    """Return *True* if *line* looks like a chapter heading."""
    stripped = line.strip()
    if not stripped:
        return False

    # Explicit patterns
    for pat in _CHAPTER_PATTERNS:
        if pat.match(stripped):
            return True

    # ALL-CAPS short lines (likely section titles)
    if (
        stripped.isupper()
        and 3 < len(stripped) < 60
        and not stripped.isdigit()
    ):
        return True

    return False


def extract_txt(txt_path: Path) -> str:
    """Extract text from a plain-text file with basic chapter detection.

    Tries UTF-8 first, falling back to latin-1.  Lines that look like
    chapter headings (``Chapter X``, ALL-CAPS short lines, Roman numeral
    lines) are rewritten as ``=== CHAPTER: … ===`` markers.

    Args:
        txt_path: Path to the ``.txt`` file.

    Returns:
        The extracted (and lightly annotated) text.
    """
    # Read with encoding fallback
    raw_text: str | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            raw_text = txt_path.read_text(encoding=encoding)
            print_info(f"Read text file with [bold]{encoding}[/bold] encoding")
            break
        except UnicodeDecodeError:
            continue

    if raw_text is None:
        raise RuntimeError(f"Could not decode {txt_path} with UTF-8 or latin-1")

    lines = raw_text.splitlines()
    total = len(lines)
    print_info(f"TXT file has {total:,} line(s)")

    output_lines: list[str] = []
    for idx, line in enumerate(lines):
        if (idx + 1) % 5000 == 0:
            print_info(f"Processing line {idx + 1}/{total}...")

        if _is_chapter_line(line):
            heading = line.strip().rstrip(".:—-").strip()
            output_lines.append(f"\n\n=== CHAPTER: {heading} ===\n\n")
        else:
            output_lines.append(line)

    return "\n".join(output_lines)
