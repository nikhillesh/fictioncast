"""File I/O utilities for the FictionCast pipeline.

Handles project directory creation, JSON persistence, and stage tracking.
All paths use ``pathlib.Path`` throughout.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


# -- Constants ----------------------------------------------------------------

_PROJECT_SUBDIRS: list[str] = [
    "source",
    "stage_1_ingest",
    "stage_2_parse",
    "stage_3_scenes",
    "stage_4_tts",
    "stage_5_prompts",
    "stage_6_images",
    "approved",
    "output",
    "logs",
]

_SUPPORTED_FORMATS: dict[str, str] = {
    ".pdf": "pdf",
    ".epub": "epub",
    ".txt": "txt",
}


# -- Filename helpers ---------------------------------------------------------


def sanitize_filename(name: str) -> str:
    """Convert a book title to a safe, filesystem-friendly folder name.

    Rules applied (in order):
        1. Convert to lowercase.
        2. Replace whitespace runs with a single underscore.
        3. Strip everything except alphanumerics, underscores, and hyphens.
        4. Collapse consecutive underscores.
        5. Strip leading/trailing underscores/hyphens.

    Args:
        name: Human-readable name (e.g. a book title).

    Returns:
        A sanitised string safe for use as a directory name.

    Raises:
        ValueError: If the resulting name is empty after sanitisation.
    """
    slug = name.lower()
    slug = re.sub(r"\s+", "_", slug)
    slug = re.sub(r"[^a-z0-9_\-]", "", slug)
    slug = re.sub(r"_+", "_", slug)
    slug = slug.strip("_-")
    if not slug:
        raise ValueError(
            f"Sanitised filename is empty for input: {name!r}"
        )
    return slug


# -- Project creation / loading -----------------------------------------------


def _detect_format(book_path: Path) -> str:
    """Detect source format from the file extension.

    Args:
        book_path: Path to the source ebook.

    Returns:
        One of ``"pdf"``, ``"epub"``, ``"txt"``.

    Raises:
        ValueError: If the extension is not supported.
    """
    ext = book_path.suffix.lower()
    fmt = _SUPPORTED_FORMATS.get(ext)
    if fmt is None:
        supported = ", ".join(sorted(_SUPPORTED_FORMATS))
        raise ValueError(
            f"Unsupported source format '{ext}'. "
            f"Supported extensions: {supported}"
        )
    return fmt


def _iso_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def create_project(book_path: Path, projects_dir: Path) -> Path:
    """Create the full per-book project directory tree.

    Steps performed:
        1. Derive a safe folder name from the book filename (stem).
        2. Create all required sub-directories.
        3. Copy the source ebook into ``source/``.
        4. Write an initial ``project.json`` manifest.

    Args:
        book_path: Absolute path to the source ebook file.
        projects_dir: Root ``projects/`` directory where all books live.

    Returns:
        Path to the newly created project directory.

    Raises:
        FileNotFoundError: If *book_path* does not exist.
        ValueError: If the source format is unsupported.
    """
    if not book_path.exists():
        raise FileNotFoundError(f"Source ebook not found: {book_path}")

    folder_name = sanitize_filename(book_path.stem)
    project_dir = projects_dir / folder_name
    project_dir.mkdir(parents=True, exist_ok=True)

    # Create sub-directories
    for subdir in _PROJECT_SUBDIRS:
        (project_dir / subdir).mkdir(exist_ok=True)

    # Copy source file
    dest = project_dir / "source" / book_path.name
    if not dest.exists():
        shutil.copy2(book_path, dest)

    # Detect format and build initial manifest
    manifest_path = project_dir / "project.json"
    if not manifest_path.exists():
        source_format = _detect_format(book_path)
        now = _iso_now()
        manifest: dict = {
            "book_title": book_path.stem,
            "book_author": "Unknown",
            "source_file": str(book_path),
            "source_format": source_format,
            "created_at": now,
            "updated_at": now,
            "stages_completed": [],
            "total_scenes": 0,
            "total_cost_usd": 0.0,
            "config_overrides": {},
        }
        save_project(project_dir, manifest)
    return project_dir


def load_project(project_dir: Path) -> dict:
    """Load and return the ``project.json`` manifest.

    Args:
        project_dir: Path to the project's root directory.

    Returns:
        Parsed manifest as a dictionary.

    Raises:
        FileNotFoundError: If ``project.json`` does not exist in *project_dir*.
    """
    manifest_path = project_dir / "project.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No project.json found in {project_dir}. "
            "Is this a valid FictionCast project?"
        )
    return read_json(manifest_path)  # type: ignore[return-value]


def save_project(project_dir: Path, manifest: dict) -> None:
    """Write ``project.json`` with pretty formatting.

    Args:
        project_dir: Path to the project's root directory.
        manifest: The manifest dictionary to persist.
    """
    write_json(project_dir / "project.json", manifest)


# -- Generic JSON helpers -----------------------------------------------------


def read_json(path: Path) -> dict | list:
    """Read and parse a JSON file.

    Args:
        path: Absolute path to the JSON file.

    Returns:
        Parsed JSON content (dict or list).

    Raises:
        FileNotFoundError: If *path* does not exist.
        json.JSONDecodeError: If the file content is not valid JSON.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    text = path.read_text(encoding="utf-8")
    return json.loads(text)


def write_json(path: Path, data: dict | list) -> None:
    """Write data to a JSON file with ``indent=2``.

    Parent directories are created automatically if they do not exist.

    Args:
        path: Destination path for the JSON file.
        data: Serialisable dict or list to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# -- Stage tracking -----------------------------------------------------------


def mark_stage_complete(project_dir: Path, stage: int) -> None:
    """Record a pipeline stage as completed in ``project.json``.

    Adds *stage* to the ``stages_completed`` list (if not already present)
    and updates the ``updated_at`` timestamp.

    Args:
        project_dir: Path to the project's root directory.
        stage: Stage number that has just completed (e.g. ``1``).
    """
    manifest = load_project(project_dir)
    completed: list[int] = manifest.get("stages_completed", [])
    if stage not in completed:
        completed.append(stage)
        completed.sort()
    manifest["stages_completed"] = completed
    manifest["updated_at"] = _iso_now()
    save_project(project_dir, manifest)
