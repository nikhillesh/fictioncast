"""Stage 4 — TTS Audio Generation.

Reads the scene list produced by Stage 3, generates an MP3 audio file
for every scene via a :class:`TTSProvider`, and writes them to
``stage_4_tts/``.

Supports **resume** — existing audio files are skipped so a partially
completed run can be continued.
"""

from __future__ import annotations

from pathlib import Path

from fictioncast.models import SceneList
from fictioncast.providers.tts import TTSProvider
from fictioncast.utils.file_io import read_json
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


def run_tts(project_dir: Path, tts_provider: TTSProvider) -> Path:
    """Run the TTS audio generation stage for a single book.

    For each scene in ``scenes.json`` an MP3 file is generated via the
    given *tts_provider*.  Files that already exist on disk are skipped,
    enabling easy resume after interruption.

    Args:
        project_dir: Root folder for this book's project.
        tts_provider: Configured TTS provider instance.

    Returns:
        Path to the ``stage_4_tts/`` directory containing all MP3 files.

    Raises:
        FileNotFoundError: If ``scenes.json`` is missing.
    """
    scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
    if not scenes_path.exists():
        raise FileNotFoundError(
            f"Stage 3 output not found at {scenes_path}. "
            "Run scene_split first."
        )

    scene_data = read_json(scenes_path)
    scene_list = SceneList.from_dict(scene_data)
    total_scenes = len(scene_list.scenes)
    print_info(
        f"Book: [bold]{scene_list.book_title}[/bold] — "
        f"{total_scenes} scene(s) to generate"
    )

    output_dir = project_dir / "stage_4_tts"
    output_dir.mkdir(parents=True, exist_ok=True)

    skipped = 0
    generated = 0

    with create_progress() as progress:
        task = progress.add_task(
            "[cyan]Generating audio…",
            total=total_scenes,
        )

        for scene in scene_list.scenes:
            output_path = output_dir / f"scene_{scene.scene_id}.mp3"

            # Resume capability — skip already-generated files
            if output_path.exists() and output_path.stat().st_size > 0:
                skipped += 1
                progress.advance(task)
                continue

            tts_provider.generate_speech(scene.text, output_path)
            generated += 1
            progress.advance(task)

    # Summary
    if skipped > 0:
        print_info(
            f"Skipped {skipped} existing file(s), "
            f"generated {generated} new file(s)"
        )

    tts_cost = tts_provider.get_cost()
    print_success(
        f"TTS generation complete — {generated + skipped} audio file(s) "
        f"in [bold]{output_dir.name}/[/bold]"
    )
    if tts_cost > 0:
        print_cost("TTS narration", tts_cost)

    return output_dir
