"""Stage 5: Image Prompt Generation.

Transforms scene metadata into detailed image generation prompts using an LLM,
incorporating global style profiles.
"""
import json
from pathlib import Path

from fictioncast.providers.llm import LLMProvider
from fictioncast.utils.file_io import read_json, write_json
from fictioncast.utils.logging import print_info, create_progress


def run_prompts(
    project_dir: Path,
    llm: LLMProvider,
    style_profile: str,
    characters: dict | None = None,
    landmarks: dict | None = None,
    items: dict | None = None,
    environment: dict | None = None,
) -> Path:
    """Generate image prompts for all scenes.

    Reads from ``stage_3_scenes/scenes.json`` and writes to
    ``stage_5_prompts/prompts.json``.

    Args:
        project_dir: The project root directory.
        llm: The configured LLM provider to use for generation.
        style_profile: The global style profile to append to all prompts.
        characters: Optional character bible to enforce visual continuity.
        landmarks: Optional landmarks bible.
        items: Optional items bible.
        environment: Optional environment bible.

    Returns:
        Path to the generated prompts.json file.
    """
    scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
    if not scenes_path.exists():
        raise FileNotFoundError(f"Scenes file not found at {scenes_path}")

    out_dir = project_dir / "stage_5_prompts"
    out_dir.mkdir(exist_ok=True, parents=True)
    out_path = out_dir / "prompts.json"

    scene_data = read_json(scenes_path)
    if not isinstance(scene_data, dict) or "scenes" not in scene_data:
        raise ValueError("Invalid scenes.json format. Expected dict with 'scenes' key.")

    scenes = scene_data["scenes"]
    total = len(scenes)

    print_info(f"Generating comic panel prompts for {total} scenes using style: '{style_profile}'")

    generated_scenes = []

    # Use rich progress bar
    with create_progress() as progress:
        task = progress.add_task("[cyan]Generating prompts...", total=total)

        for scene in scenes:
            scene_id = scene.get("scene_id", f"scene_{len(generated_scenes)}")
            title = scene.get("title", scene_id)
            
            panel_data = llm.generate_panel_prompts(
                scene,
                style_profile=style_profile,
                characters_bible=characters,
                landmarks_bible=landmarks,
                items_bible=items,
                environment_bible=environment,
            )
            
            generated_scenes.append({
                "scene_id": scene_id,
                "title": title,
                "layout_type": panel_data.get("layout_type", "vertical_2"),
                "panels": panel_data.get("panels", []),
                "single_prompt": panel_data.get("single_prompt", ""),
            })
            
            progress.advance(task)

    result_data = {
        "book_title": scene_data.get("book_title", "Unknown"),
        "style_profile": style_profile,
        "total_scenes": len(generated_scenes),
        "scenes": generated_scenes,
    }

    write_json(out_path, result_data)
    print_info(f"Saved {len(generated_scenes)} scene prompts to {out_path.name}")

    return out_path
