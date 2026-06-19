"""Stage 3 — AI Scene Splitting.

Reads the structured book JSON, sends each chapter's text to an
:class:`LLMProvider` for scene-boundary detection, and writes out
``scenes.json`` containing a sequential list of :class:`Scene` objects.
"""

from __future__ import annotations

from pathlib import Path

from fictioncast.models import Book, Chapter, Scene, SceneList
from fictioncast.providers.llm import LLMProvider
from fictioncast.utils.file_io import read_json, write_json, load_project, save_project
from fictioncast.utils.logging import (
    create_progress,
    print_cost,
    print_info,
    print_success,
    print_warning,
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_scene_split(
    project_dir: Path,
    llm: LLMProvider,
    granularity: str = "medium",
    ambient_tracks: list[str] | None = None,
) -> Path:
    """Run the scene-splitting stage for a single book.

    For every chapter the LLM identifies scene boundaries, producing a
    flat, sequentially-numbered list of scenes (``scene_001``,
    ``scene_002``, …).

    Args:
        project_dir: Root folder for this book's project.
        llm: Configured LLM provider instance.
        granularity: One of ``"fine"``, ``"medium"``, or ``"coarse"``.
        ambient_tracks: List of filenames in the ambient library.

    Returns:
        Path to the generated ``scenes.json``.

    Raises:
        FileNotFoundError: If ``structured.json`` is missing.
    """
    structured_path = project_dir / "stage_2_parse" / "structured.json"
    if not structured_path.exists():
        raise FileNotFoundError(
            f"Stage 2 output not found at {structured_path}. Run parse first."
        )

    book_data = read_json(structured_path)
    book = Book.from_dict(book_data)
    print_info(
        f"Book: [bold]{book.title}[/bold] — "
        f"{len(book.chapters)} chapter(s), granularity={granularity}"
    )

    all_scenes: list[Scene] = []
    global_scene_idx = 0

    with create_progress() as progress:
        task = progress.add_task(
            "[cyan]Splitting scenes…",
            total=len(book.chapters),
        )

        for chapter in book.chapters:
            chapter_text = build_chapter_text(chapter)

            if not chapter_text.strip():
                print_warning(
                    f"Chapter {chapter.index} "
                    f"('{chapter.title}') is empty — skipping."
                )
                progress.advance(task)
                continue

            # Call the LLM
            scene_dicts = llm.split_scenes(
                chapter_text=chapter_text,
                chapter_index=chapter.index,
                chapter_title=chapter.title,
                granularity=granularity,
                ambient_tracks=ambient_tracks,
            )

            for scene_dict in scene_dicts:
                global_scene_idx += 1
                scene_id = f"{global_scene_idx:03d}"

                scene = Scene(
                    scene_id=scene_id,
                    chapter_index=chapter.index,
                    title=scene_dict.get("title", f"Scene {scene_id}"),
                    location=scene_dict.get("location", "Unknown"),
                    time_of_day=scene_dict.get("time_of_day", "unknown"),
                    mood=scene_dict.get("mood", "neutral"),
                    characters=scene_dict.get("characters", []),
                    key_visuals=scene_dict.get("key_visuals", []),
                    ambient_tracks=scene_dict.get("ambient_tracks", []),
                    recommended_ambient=scene_dict.get("recommended_ambient", []),
                    text=scene_dict.get("text", ""),
                )
                all_scenes.append(scene)

            progress.advance(task)

    # Wrap in SceneList and persist
    scene_list = SceneList(
        book_title=book.title,
        total_scenes=len(all_scenes),
        scenes=all_scenes,
    )

    output_dir = project_dir / "stage_3_scenes"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "scenes.json"
    write_json(output_path, scene_list.to_dict())

    # Update project manifest with scene count
    try:
        manifest = load_project(project_dir)
        manifest["total_scenes"] = len(all_scenes)
        save_project(project_dir, manifest)
    except FileNotFoundError:
        pass

    llm_cost = llm.get_cost()
    print_success(
        f"Scene splitting complete — [bold]{len(all_scenes)}[/bold] scenes "
        f"across {len(book.chapters)} chapter(s)"
    )
    if llm_cost > 0:
        print_cost("LLM scene splitting", llm_cost)

    return output_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_chapter_text(chapter: Chapter) -> str:
    """Join all paragraph texts in a chapter with double newlines.

    Args:
        chapter: A :class:`Chapter` instance.

    Returns:
        The concatenated chapter text.
    """
    return "\n\n".join(para.text for para in chapter.paragraphs)
