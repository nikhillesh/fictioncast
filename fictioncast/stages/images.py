"""Stage 6: Image Generation and Gradio Review UI.

Pre-generates all images using the ImageProvider, then launches a Gradio
web UI for the user to review, edit prompts, regenerate, and approve images.
"""
import json
import shutil
import logging
import time
from pathlib import Path
from PIL import Image, ImageDraw

from fictioncast.providers.image import ImageProvider
from fictioncast.utils.file_io import read_json, write_json
from fictioncast.utils.logging import print_info, print_warning, create_progress

log = logging.getLogger(__name__)

LAYOUT_REGISTRY = {
    # 2 Panels
    "vertical_2": [
        (0.0, 0.0, 0.5, 1.0),
        (0.5, 0.0, 1.0, 1.0)
    ],
    "horizontal_2_uneven_top": [
        (0.0, 0.0, 1.0, 0.4),
        (0.0, 0.4, 1.0, 1.0)
    ],
    "horizontal_2_uneven_bottom": [
        (0.0, 0.0, 1.0, 0.6),
        (0.0, 0.6, 1.0, 1.0)
    ],
    # 3 Panels
    "vertical_3": [
        (0.0, 0.0, 0.333333, 1.0),
        (0.333333, 0.0, 0.666667, 1.0),
        (0.666667, 0.0, 1.0, 1.0)
    ],
    "split_v_h2": [
        (0.0, 0.0, 0.5, 1.0),
        (0.5, 0.0, 1.0, 0.4),
        (0.5, 0.4, 1.0, 1.0)
    ],
    "split_h2_v": [
        (0.0, 0.0, 0.5, 0.4),
        (0.0, 0.4, 0.5, 1.0),
        (0.5, 0.0, 1.0, 1.0)
    ],
    "split_h_v2": [
        (0.0, 0.0, 1.0, 0.4),
        (0.0, 0.4, 0.5, 1.0),
        (0.5, 0.4, 1.0, 1.0)
    ],
    "horizontal_3_uneven": [
        (0.0, 0.0, 1.0, 0.3),
        (0.0, 0.3, 1.0, 0.7),
        (0.0, 0.7, 1.0, 1.0)
    ],
    "split_h_v3": [
        (0.0, 0.0, 1.0, 0.4),
        (0.0, 0.4, 0.333333, 1.0),
        (0.333333, 0.4, 0.666667, 1.0),
        (0.666667, 0.4, 1.0, 1.0)
    ],
    "split_v_h3": [
        (0.0, 0.0, 0.5, 1.0),
        (0.5, 0.0, 1.0, 0.3),
        (0.5, 0.3, 1.0, 0.7),
        (0.5, 0.7, 1.0, 1.0)
    ],
    # 4 Panels
    "split_v2_h2": [
        (0.0, 0.0, 0.5, 0.4),
        (0.0, 0.4, 0.5, 1.0),
        (0.5, 0.0, 1.0, 0.6),
        (0.5, 0.6, 1.0, 1.0)
    ]
}

# DALL-E 3 supported sizes
_DALLE3_SIZES = ["1024x1024", "1792x1024", "1024x1792"]


def _get_panel_dalle_size(
    layout_type: str,
    panel_index: int,
    canvas_w: int = 1920,
    canvas_h: int = 1080,
) -> str:
    """Return the best DALL-E 3 size for a panel cell given its aspect ratio.

    DALL-E 3 supports:
      - 1024×1024  (square,    AR ≈ 1.0)
      - 1792×1024  (landscape, AR ≈ 1.75)
      - 1024×1792  (portrait,  AR ≈ 0.57)

    We pick based on the panel cell's pixel aspect ratio.
    """
    cells = LAYOUT_REGISTRY.get(layout_type, LAYOUT_REGISTRY["vertical_2"])
    if panel_index >= len(cells):
        return "1024x1024"
    xmin, ymin, xmax, ymax = cells[panel_index]
    cell_w = (xmax - xmin) * canvas_w
    cell_h = (ymax - ymin) * canvas_h
    if cell_h == 0:
        return "1024x1024"
    ar = cell_w / cell_h
    if ar > 1.3:
        return "1792x1024"   # landscape panel
    if ar < 0.95:
        return "1024x1792"   # portrait panel  (includes vertical_2 at AR≈0.89)
    return "1024x1024"       # near-square


def compile_stitched_image(panels_paths: list[Path], layout_type: str, output_path: Path, width: int = 1920, height: int = 1080, gutter: int = 10) -> None:
    canvas = Image.new("RGB", (width, height), "white")
    cells = LAYOUT_REGISTRY.get(layout_type)
    if not cells:
        num_panels = len(panels_paths)
        if num_panels == 2:
            cells = LAYOUT_REGISTRY["vertical_2"]
        elif num_panels == 3:
            cells = LAYOUT_REGISTRY["vertical_3"]
        else:
            cells = LAYOUT_REGISTRY["split_v2_h2"]
            
    for idx, panel_path in enumerate(panels_paths):
        if idx >= len(cells):
            break
            
        xmin, ymin, xmax, ymax = cells[idx]
        x_start = int(xmin * width)
        x_end = int(xmax * width)
        y_start = int(ymin * height)
        y_end = int(ymax * height)
        
        if xmin > 0:
            x_start += gutter // 2
        if xmax < 1.0:
            x_end -= gutter // 2
        if ymin > 0:
            y_start += gutter // 2
        if ymax < 1.0:
            y_end -= gutter // 2
            
        cell_w = x_end - x_start
        cell_h = y_end - y_start
        
        if cell_w <= 0 or cell_h <= 0:
            continue
            
        try:
            with Image.open(panel_path) as img:
                img_w, img_h = img.size
                target_ratio = cell_w / cell_h
                img_ratio = img_w / img_h
                
                if img_ratio > target_ratio:
                    crop_h = img_h
                    crop_w = int(crop_h * target_ratio)
                    x_offset = (img_w - crop_w) // 2
                    crop_box = (x_offset, 0, x_offset + crop_w, crop_h)
                else:
                    crop_w = img_w
                    crop_h = int(crop_w / target_ratio)
                    y_offset = (img_h - crop_h) // 2
                    crop_box = (0, y_offset, crop_w, y_offset + crop_h)
                    
                cropped = img.crop(crop_box)
                resized = cropped.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(resized, (x_start, y_start))
        except Exception as e:
            placeholder = Image.new("RGB", (cell_w, cell_h), "gray")
            canvas.paste(placeholder, (x_start, y_start))
            log.error(f"Failed to process panel {panel_path}: {e}")
            
    canvas.save(output_path)

def run_images(
    project_dir: Path,
    image_provider: ImageProvider,
) -> Path:
    """Run image generation and interactive review.

    Reads from ``stage_3_scenes/scenes.json`` and ``stage_5_prompts/prompts.json``.
    Generates images into ``stage_6_images/``, then launches a Gradio UI.
    Approved images are saved to ``approved/``.

    Args:
        project_dir: The project root directory.
        image_provider: The configured image provider.

    Returns:
        Path to the approved directory.
    """
    scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
    prompts_path = project_dir / "stage_5_prompts" / "prompts.json"
    
    if not scenes_path.exists() or not prompts_path.exists():
        raise FileNotFoundError("Missing scenes or prompts JSON files.")

    out_dir = project_dir / "stage_6_images"
    out_dir.mkdir(exist_ok=True, parents=True)
    
    approved_dir = project_dir / "approved"
    approved_dir.mkdir(exist_ok=True, parents=True)

    scenes_data = read_json(scenes_path).get("scenes", [])
    prompts_full = read_json(prompts_path)
    prompts_data = prompts_full.get("scenes", prompts_full.get("prompts", []))
    style_profile = prompts_full.get("style_profile", "")

    if len(scenes_data) != len(prompts_data):
        raise ValueError("Mismatch between number of scenes and prompts.")

    total = len(scenes_data)

    # Load config to get layout generation mode
    from fictioncast.config import load_config
    config = load_config()
    layout_mode = config.image_layout_generation_mode

    # ------------------------------------------------------------------
    # Part A: Pre-generate missing images
    # ------------------------------------------------------------------
    print_info(f"Checking {total} scenes for generated images (mode: {layout_mode})...")
    
    # Minimum file size to consider a real (non-mock) generated image.
    # Real DALL-E images are always >100 KB; mock PIL placeholders are <20 KB.
    _MIN_REAL_IMAGE_SIZE = 50 * 1024  # 50 KB

    missing_indices = []
    for i, prompt_item in enumerate(prompts_data):
        scene_id = prompt_item["scene_id"]

        def _is_real_image(p: Path) -> bool:
            return p.exists() and p.stat().st_size >= _MIN_REAL_IMAGE_SIZE

        # Check if already approved with a real image (not a tiny mock placeholder)
        appr_png = approved_dir / f"{scene_id}.png"
        appr_jpg = approved_dir / f"{scene_id}.jpg"
        if _is_real_image(appr_png) or _is_real_image(appr_jpg):
            continue

        # Check if already generated in stage_6_images (composites only, not panels/thumbs)
        scene_files = [
            p for p in out_dir.glob(f"{scene_id}_*.*")
            if not p.name.startswith("thumb_") and "_panel_" not in p.name
            and _is_real_image(p)
        ]
        if _is_real_image(out_dir / f"{scene_id}.png") or _is_real_image(out_dir / f"{scene_id}.jpg"):
            scene_files.append(out_dir / f"{scene_id}.png")

        if scene_files:
            continue

        missing_indices.append(i)


    if missing_indices:
        print_info(f"Generating {len(missing_indices)} missing images/panels. This may take a while...")
        with create_progress() as progress:
            task = progress.add_task("[magenta]Generating images...", total=len(missing_indices))
            
            for idx in missing_indices:
                prompt_item = prompts_data[idx]
                scene_id = prompt_item["scene_id"]
                
                if layout_mode == "stitched":
                    panels = prompt_item.get("panels", [])
                    layout_type = prompt_item.get("layout_type", "vertical_2")
                    panel_paths = []
                    for panel in panels:
                        p_idx = panel["panel_index"]
                        p_prompt = panel["prompt"]
                        p_path = out_dir / f"{scene_id}_panel_{p_idx}.png"

                        # Determine the best DALL-E size for this panel's aspect ratio
                        panel_size = _get_panel_dalle_size(layout_type, p_idx)

                        # Regenerate if missing OR if it's a small mock placeholder (<50KB)
                        if not p_path.exists() or p_path.stat().st_size < _MIN_REAL_IMAGE_SIZE:
                            image_provider.generate_image(p_prompt, p_path, style_profile, size=panel_size)
                        panel_paths.append(p_path)

                    # Stitch all panels into a single composite
                    composite_path = out_dir / f"{scene_id}_{int(time.time())}.png"
                    compile_stitched_image(panel_paths, layout_type, composite_path)
                else:
                    # Single prompt mode
                    prompt = prompt_item.get("single_prompt", prompt_item.get("prompt", ""))
                    output_path = out_dir / f"{scene_id}_{int(time.time())}.png"
                    image_provider.generate_image(prompt, output_path, style_profile)
                    
                progress.advance(task)

    # ------------------------------------------------------------------
    # Part B: Gradio Review UI
    # ------------------------------------------------------------------
    print_info("All images generated. Launching review UI...")
    _launch_gradio_ui(project_dir, scenes_data, prompts_data, out_dir, approved_dir, image_provider, style_profile)

    # After Gradio closes, verify if all scenes are approved with real (non-mock) images
    _MIN_APPROVED_SIZE = 50 * 1024  # 50 KB — same threshold as generation check
    approved_count = 0
    for scene in scenes_data:
        scene_id = scene["scene_id"]
        appr_png = approved_dir / f"{scene_id}.png"
        appr_jpg = approved_dir / f"{scene_id}.jpg"
        if any(p.exists() and p.stat().st_size >= _MIN_APPROVED_SIZE for p in [appr_png, appr_jpg]):
            approved_count += 1

    if approved_count < total:
        print_warning(f"Only {approved_count}/{total} images were approved. Please run this stage again later to finish.")
        # Raise an exception so the pipeline doesn't advance to Stage 7
        raise RuntimeError("Image review not fully completed. Exited before all images were approved.")

    return approved_dir

def get_smart_narration_summary(scene_text: str, max_sentences_per_para: int = 1, max_total_chars: int = 600) -> str:
    """Generate a robust, concise description of non-dialogue narration in the scene.
    
    Ensures that dialogue is stripped and verbatim narration is collected up to max_total_chars.
    Handles single-newline line wraps, middle initials/abbreviations, and falls back to
    full narration if the initial summary is too short.
    """
    import re
    
    # 1. Normalize line wraps and reconstruct paragraphs
    raw_paras = [p.strip() for p in scene_text.split("\n\n") if p.strip()]
    
    if len(raw_paras) <= 1 and "\n" in scene_text:
        lines = [line.strip() for line in scene_text.splitlines() if line.strip()]
        reconstructed = []
        current = []
        for i, line in enumerate(lines):
            current.append(line)
            ends_with_terminator = line[-1] in {'.', '!', '?', '"', '”', '’'} if line else False
            next_line_starts_new = False
            if i + 1 < len(lines) and lines[i+1]:
                next_line = lines[i+1]
                next_line_starts_new = next_line[0].isupper() or next_line[0] in {'"', '“', '—', '-'} or next_line[0].isdigit()
                
            if ends_with_terminator and next_line_starts_new:
                reconstructed.append(" ".join(current))
                current = []
        if current:
            reconstructed.append(" ".join(current))
        raw_paras = reconstructed
    else:
        cleaned_paras = []
        for p in raw_paras:
            lines = [line.strip() for line in p.splitlines() if line.strip()]
            cleaned_paras.append(" ".join(lines))
        raw_paras = cleaned_paras

    # 2. Extract sentences using abbreviation-aware logic
    DIALOGUE_STARTERS = {'"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "\u2014", "-"}
    ABBREVIATIONS = {
        "mr", "mrs", "dr", "ms", "prof", "sr", "jr", "st", "co", "corp", "inc", "ltd", "approx", 
        "vs", "etc", "e.g", "i.e", "al", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", 
        "oct", "nov", "dec"
    }

    def extract_from_paras(max_sentences):
        summary_sentences = []
        for p in raw_paras:
            p_clean = p.strip()
            if not p_clean or p_clean[0] in DIALOGUE_STARTERS:
                continue
                
            raw_sentences = re.split(r'(?<=[.!?])\s+', p_clean)
            sentences = []
            temp = ""
            for s in raw_sentences:
                s = s.strip()
                if not s:
                    continue
                if temp:
                    temp = temp + " " + s
                else:
                    temp = s
                    
                words = temp.split()
                if words:
                    last_word = words[-1].lower().rstrip('.!?')
                    is_abbrev = len(last_word) == 1 and last_word.isalpha()
                    if not is_abbrev:
                        is_abbrev = last_word in ABBREVIATIONS
                    if is_abbrev:
                        continue
                        
                sentences.append(temp)
                temp = ""
            if temp:
                sentences.append(temp)
                
            if max_sentences is not None:
                summary_sentences.extend(sentences[:max_sentences])
            else:
                summary_sentences.extend(sentences)
        return summary_sentences

    # Try with the requested max_sentences_per_para limit
    summary_sentences = extract_from_paras(max_sentences_per_para)
    
    # 3. Fallback: if the summary is very short (e.g., < 40 chars) but there is more narration available,
    # run again without the sentence-per-paragraph limit to get a richer verbatim description
    summary_len = sum(len(s) for s in summary_sentences)
    if summary_len < 40 and max_sentences_per_para is not None:
        full_sentences = extract_from_paras(None)
        if len(full_sentences) > len(summary_sentences):
            summary_sentences = full_sentences

    # 4. If we still have nothing (e.g. 100% dialogue), fall back to raw text
    if not summary_sentences:
        for p in raw_paras:
            summary_sentences.append(p.strip())

    # 5. Join sentences together up to max_total_chars
    summary_parts = []
    current_length = 0
    for s in summary_sentences:
        if current_length + len(s) + (1 if summary_parts else 0) > max_total_chars:
            if not summary_parts:
                truncated = s[:max_total_chars]
                if ' ' in truncated:
                    summary_parts.append(truncated.rsplit(' ', 1)[0] + "...")
                else:
                    summary_parts.append(truncated + "...")
            break
        summary_parts.append(s)
        current_length += len(s) + (1 if len(summary_parts) > 1 else 0)
        
    summary = " ".join(summary_parts)
    return summary


def _launch_gradio_ui(
    project_dir: Path,
    scenes_data: list[dict],
    prompts_data: list[dict],
    images_dir: Path,
    approved_dir: Path,
    image_provider: ImageProvider,
    style_profile: str,
):
    import gradio as gr
    from PIL import Image
    from fictioncast.config import load_config
    
    # Load config to get ambient directory and layout mode
    config = load_config()
    layout_mode = config.image_layout_generation_mode
    avail_tracks = []
    if config.ambient_dir and config.ambient_dir.exists():
        avail_tracks = [p.name for p in config.ambient_dir.glob("*.*") if p.suffix.lower() in [".mp3", ".wav"]]

    def _get_thumbnail(image_path_str: str) -> str:
        """Return path to a 128x128 thumbnail, generating it if needed."""
        p = Path(image_path_str)
        # Store all thumbnails inside images_dir (stage_6_images) to avoid cluttering the approved/ folder
        t = images_dir / f"thumb_{p.name}"
        if not t.exists():
            try:
                with Image.open(p) as img:
                    img.thumbnail((128, 128))
                    img.save(t)
            except Exception as e:
                log.warning(f"Could not generate thumbnail for {p.name}: {e}")
                return image_path_str  # fallback to original
        return str(t)

    # Images below this size are considered mock placeholders and are ignored
    # in the gallery. Real DALL-E images are always >100 KB.
    _GALLERY_MIN_SIZE = 50 * 1024  # 50 KB

    def get_scene_images(scene_id: str) -> list[str]:
        """Find all generated images for a scene, returning the approved one first."""
        others = []
        for p in images_dir.glob(f"{scene_id}*.*"):
            if p.suffix in [".png", ".jpg"] and not p.name.startswith("thumb_"):
                # Ensure the filename belongs exactly to this scene ID (either exact match or followed by underscore)
                if p.stem != scene_id and not p.stem.startswith(f"{scene_id}_"):
                    continue
                # Skip panel assets — only show composites / full images
                if "_panel_" in p.name:
                    continue
                # Skip small/corrupt/mock files
                if p.stat().st_size < _GALLERY_MIN_SIZE:
                    continue
                others.append(p)

        # Sort others by newest first
        others.sort(key=lambda x: x.stat().st_mtime, reverse=True)

        paths = []
        # Approved images take top priority (same size gate)
        appr_png = approved_dir / f"{scene_id}.png"
        appr_jpg = approved_dir / f"{scene_id}.jpg"
        appr_path = appr_png if appr_png.exists() else (appr_jpg if appr_jpg.exists() else None)

        if appr_path and appr_path.stat().st_size >= _GALLERY_MIN_SIZE:
            paths.append(appr_path)
            # Remove the duplicate of the approved image from others (by file size)
            appr_size = appr_path.stat().st_size
            others = [p for p in others if p.stat().st_size != appr_size]

        paths.extend(others)
        return [str(p) for p in paths]

    # Pre-generate thumbnails for all scenes at startup
    print_info("Preparing gallery thumbnails...")
    for scene in scenes_data:
        for p_str in get_scene_images(scene["scene_id"]):
            _get_thumbnail(p_str)

    def get_scene_state(index: int, selected_override: str = None):
        if not scenes_data:
            empty_tup = (
                0, "", "", "", "", None, [], None, "", gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(visible=False), gr.update(visible=False)
            )
            for _ in range(4): empty_tup += (gr.update(visible=False), gr.update(visible=False, value=""))
            return empty_tup
            
        index = max(0, min(index, len(scenes_data) - 1))
        scene = scenes_data[index]
        scene_id = scene["scene_id"]
        
        prompt_item = prompts_data[index] if index < len(prompts_data) else {}
        single_prompt = prompt_item.get("single_prompt", prompt_item.get("prompt", ""))
        panels = prompt_item.get("panels", [])
        
        images = get_scene_images(scene_id)
        thumbs = [_get_thumbnail(p) for p in images]
        
        img_path = selected_override if (selected_override and Path(selected_override).exists()) else (images[0] if images else None)
        gallery_val = thumbs if thumbs else None
        
        status_text = ""
        appr_png = approved_dir / f"{scene_id}.png"
        appr_jpg = approved_dir / f"{scene_id}.jpg"
        appr_real = next((p for p in [appr_png, appr_jpg] if p.exists() and p.stat().st_size >= _GALLERY_MIN_SIZE), None)
        if appr_real:
            status_text = "✅ **Approved**"
        elif not images:
            status_text = "⏳ **Awaiting generation — images will appear after DALL-E completes.**"
            
        scene_info = f"### {scene['title']}\n"
        scene_info += f"**Location:** {scene['location']}\n"
        scene_info += f"**Time/Mood:** {scene['time_of_day']} / {scene['mood']}\n"
        
        # Key Visuals and Narration Summary
        key_visuals = scene.get("key_visuals", [])
        key_visuals_md = "**Key Visuals:**\n" + "\n".join(f"- {kv}" for kv in key_visuals)
        
        narration_summary = get_smart_narration_summary(scene.get("text", ""))
        
        out_tup = [
            index,
            scene_info,
            key_visuals_md,
            narration_summary,
            single_prompt,     # prompt_input
            img_path,          # main image
            gallery_val,       # gallery (uses thumbnails)
            img_path,          # selected_path (uses high-res)
            status_text,
            gr.update(interactive=(index > 0)),
            gr.update(interactive=(index < len(scenes_data) - 1)),
            gr.update(visible=True),  # review_col
            gr.update(visible=False), # recommendations_col
            
            # Group visibility
            gr.update(visible=(layout_mode == "single_prompt")),
            gr.update(visible=(layout_mode == "stitched")),
        ]
        
        # Panel group visibility updates (gr.Group supports dynamic visibility unlike gr.Tab)
        for i in range(4):
            if layout_mode == "stitched" and i < len(panels):
                out_tup.append(gr.update(visible=True))
            else:
                out_tup.append(gr.update(visible=False))
                
        # Textbox updates
        for i in range(4):
            if layout_mode == "stitched" and i < len(panels):
                out_tup.append(gr.update(value=panels[i]["prompt"], visible=True))
            else:
                out_tup.append(gr.update(value="", visible=False))
                
        return tuple(out_tup)

    def on_gallery_select(index: int, evt: gr.SelectData):
        scene_id = scenes_data[index]["scene_id"]
        images = get_scene_images(scene_id)
        if evt.index < len(images):
            sel_path = images[evt.index]
            return sel_path, sel_path
        return None, None

    def next_scene(index: int):
        return get_scene_state(index + 1)
        
    def prev_scene(index: int):
        return get_scene_state(index - 1)

    def regenerate_image(index: int, current_prompt: str, progress=gr.Progress()):
        progress(0, desc="Initializing...")
        scene_id = scenes_data[index]["scene_id"]
        
        # Save the edited prompt to prompts.json for persistence
        prompts_data[index]["prompt"] = current_prompt
        prompts_data[index]["single_prompt"] = current_prompt
        prompts_path = project_dir / "stage_5_prompts" / "prompts.json"
        if prompts_path.exists():
            prompts_full = read_json(prompts_path)
            prompts_full["scenes"] = prompts_data
            write_json(prompts_path, prompts_full)
            
        output_path = images_dir / f"{scene_id}_{int(time.time())}.png"
        
        # Call provider
        progress(0.3, desc="Generating new image...")
        try:
            image_provider.generate_image(current_prompt, output_path, style_profile)
            progress(1.0, desc="Done!")
            # Generate thumbnail for the new image immediately
            _get_thumbnail(str(output_path))
            return get_scene_state(index, selected_override=str(output_path))
        except Exception as e:
            log.error(f"Failed to regenerate image: {e}")
            return get_scene_state(index)

    def regenerate_panel(index: int, panel_prompt: str, panel_idx: int, progress=gr.Progress()):
        progress(0, desc="Initializing...")
        scene_id = scenes_data[index]["scene_id"]
        
        # Overwrite the prompt inside prompts_data
        prompts_data[index]["panels"][panel_idx]["prompt"] = panel_prompt
        
        prompts_path = project_dir / "stage_5_prompts" / "prompts.json"
        if prompts_path.exists():
            prompts_full = read_json(prompts_path)
            prompts_full["scenes"] = prompts_data
            write_json(prompts_path, prompts_full)
            
        panel_path = images_dir / f"{scene_id}_panel_{panel_idx}.png"

        # Determine best DALL-E size for this panel's aspect ratio
        layout_type_regen = prompts_data[scene_index].get("layout_type", "vertical_2")
        panel_size = _get_panel_dalle_size(layout_type_regen, panel_idx)

        progress(0.2, desc=f"Generating Panel {panel_idx + 1}...")
        try:
            image_provider.generate_image(panel_prompt, panel_path, style_profile, size=panel_size)
            
            # Re-stitch
            progress(0.7, desc="Stitching layout canvas...")
            panels = prompts_data[index]["panels"]
            panel_paths = [images_dir / f"{scene_id}_panel_{p['panel_index']}.png" for p in panels]
            
            output_path = images_dir / f"{scene_id}_{int(time.time())}.png"
            layout_type = prompts_data[index].get("layout_type", "vertical_2")
            compile_stitched_image(panel_paths, layout_type, output_path)
            
            progress(1.0, desc="Done!")
            # Generate thumbnail
            _get_thumbnail(str(output_path))
            return get_scene_state(index, selected_override=str(output_path))
        except Exception as e:
            log.error(f"Failed to regenerate panel: {e}")
            return get_scene_state(index)

    def approve_image(index: int, selected_path: str):
        scene_id = scenes_data[index]["scene_id"]
        
        if selected_path and Path(selected_path).exists():
            selected_p = Path(selected_path).resolve()
            
            # Delete old approved image if it exists
            for ext in [".png", ".jpg"]:
                old_appr = approved_dir / f"{scene_id}{ext}"
                if old_appr.exists() and old_appr.resolve() != selected_p:
                    try:
                        old_appr.unlink()
                    except Exception as e:
                        log.warning(f"Could not delete old approved image {old_appr}: {e}")
                    
            dst_path = approved_dir / f"{scene_id}{selected_p.suffix}"
            if dst_path.resolve() != selected_p:
                shutil.copy2(selected_path, dst_path)
                
        # Check if this is the last image
        if index < len(scenes_data) - 1:
            return next_scene(index)
        else:
            # Last image approved! Switch to Recommendations screen
            state = list(get_scene_state(index))
            state[11] = gr.update(visible=False) # review_col
            state[12] = gr.update(visible=True)  # recommendations_col
            return tuple(state)

    def save_ambients(*dropdown_vals):
        for i, scene in enumerate(scenes_data):
            scene["ambient_tracks"] = dropdown_vals[i]
        
        scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
        if scenes_path.exists():
            full_scenes = read_json(scenes_path)
            full_scenes["scenes"] = scenes_data
            write_json(scenes_path, full_scenes)
            
        msg = "✅ **Saved!** You can now close this browser tab and press `Ctrl+C` in the terminal to generate the final video!"
        return msg, gr.update(value="✅ Saved!", variant="secondary")

    def on_dropdown_change():
        return gr.update(value="Save Ambient Tracks & Continue", variant="primary"), ""

    def load_sample_audio(track_name):
        if not track_name:
            return None
        audio_path = config.ambient_dir / track_name
        if audio_path.exists():
            return str(audio_path.resolve())
        return None

    # Build UI
    custom_css = """
    #selected-image-display {
        height: 650px !important;
        max-height: 650px !important;
    }
    #history-gallery {
        height: 120px !important;
        min-height: 120px !important;
    }
    #history-gallery .grid-wrap {
        overflow-x: auto !important;
        overflow-y: hidden !important;
    }
    #history-gallery .grid-container,
    #history-gallery [class*="grid-container"],
    #history-gallery div[class*="grid"],
    #history-gallery .thumbnails,
    #history-gallery [class*="thumbnails"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        height: 100% !important;
        width: auto !important;
        justify-content: flex-start !important;
    }
    #history-gallery button,
    #history-gallery button[class*="gallery-item"] {
        flex: 0 0 100px !important;
        width: 100px !important;
        height: 100px !important;
        min-width: 100px !important;
        max-width: 100px !important;
        aspect-ratio: 1/1 !important;
    }
    #history-gallery button img,
    #history-gallery button[class*="gallery-item"] img {
        width: 100% !important;
        height: 100% !important;
        object-fit: cover !important;
    }
    #preview-selector ul, 
    #preview-selector [class*="options"],
    #preview-selector div[class*="options-container"] {
        max-height: 200px !important;
        overflow-y: auto !important;
    }
    """

    with gr.Blocks(title="FictionCast Image Review", css=custom_css) as app:
        gr.Markdown("# FictionCast Image Review\nReview each scene's image. Edit the prompt and regenerate if needed, then approve to save.")
        
        current_index = gr.State(value=0)
        selected_path = gr.State(value="")
        
        with gr.Column(visible=True) as review_col:
            with gr.Row():
                with gr.Column(scale=1):
                    scene_display = gr.Markdown()
                    with gr.Accordion("Scene Context & Details", open=True):
                        key_visuals_display = gr.Markdown()
                        narration_display = gr.Textbox(label="Smart Narration Summary", lines=8, interactive=False)
                    
                    # Single prompt layout elements
                    with gr.Group(visible=(layout_mode == "single_prompt")) as prompt_input_group:
                        prompt_input = gr.Textbox(label="Image Prompt", lines=6)
                        btn_regen = gr.Button("🔄 Regenerate Stitched Canvas / Image", variant="secondary")
                        
                    # Stitched panel elements — use gr.Group instead of gr.Tab
                    # because gr.Tab does not support dynamic visibility updates via gr.update()
                    panel_groups = []
                    panel_inputs = []
                    panel_regen_btns = []
                    with gr.Group(visible=(layout_mode == "stitched")) as panel_prompts_group:
                        gr.Markdown("### Comic Panels Prompts")
                        for i in range(4):
                            with gr.Group(visible=False) as pgrp:
                                gr.Markdown(f"**Panel {i+1}**", elem_id=f"panel-header-{i}")
                                tb = gr.Textbox(label=f"Prompt for Panel {i+1}", lines=5)
                                btn = gr.Button(f"🔄 Regenerate Panel {i+1}", variant="secondary", size="sm")
                                panel_groups.append(pgrp)
                                panel_inputs.append(tb)
                                panel_regen_btns.append(btn)
                                
                    status_display = gr.Markdown()
                    
                with gr.Column(scale=2):
                    with gr.Group():
                        image_display = gr.Image(label="Selected Image", type="filepath", interactive=False, height=650, show_download_button=False, elem_id="selected-image-display")
                        image_gallery = gr.Gallery(label="History (Click to select)", preview=False, columns=None, rows=None, height=120, object_fit="cover", allow_preview=False, elem_id="history-gallery")
                    
            with gr.Row():
                btn_prev = gr.Button("◀ Previous Scene")
                btn_approve = gr.Button("✅ Approve & Next", variant="primary")
                btn_next = gr.Button("Next Scene ▶")
                
        with gr.Column(visible=False) as recommendations_col:
            gr.Markdown("### Ambient Audio Assignments")
            
            with gr.Row():
                # Left Column: Scene track assignments
                with gr.Column(scale=3):
                    gr.Markdown("Select up to 4 ambient tracks for each scene to overlay. Then click Save & Continue.")
                    
                    ambient_dropdowns = []
                    for scene in scenes_data:
                        with gr.Row():
                            rec_md = f"**{scene['title']}**\n\n**AI Recommends:** {', '.join(scene.get('recommended_ambient', []))}"
                            gr.Markdown(rec_md)
                            dd = gr.Dropdown(
                                choices=avail_tracks,
                                value=scene.get("ambient_tracks", []),
                                multiselect=True,
                                max_choices=4,
                                filterable=True,
                                label="Selected Tracks",
                                interactive=True
                            )
                            ambient_dropdowns.append(dd)
                            
                # Right Column: Ambient Library Player
                with gr.Column(scale=1, min_width=300):
                    with gr.Group():
                        gr.Markdown("### 🎵 Ambient Track Preview")
                        gr.Markdown("Select a track from the library to listen to a sample before assigning it.")
                        sample_selector = gr.Dropdown(
                            choices=avail_tracks,
                            label="Select Track to Preview",
                            filterable=True,
                            interactive=True,
                            elem_id="preview-selector"
                        )
                        audio_player = gr.Audio(
                            label="Audio Player",
                            interactive=False,
                            type="filepath"
                        )
                    
            save_status = gr.Markdown()
            btn_save_ambient = gr.Button("Save Ambient Tracks & Continue", variant="primary")
            
        # Wire events
        output_components = [
            current_index,
            scene_display,
            key_visuals_display,
            narration_display,
            prompt_input,
            image_display,
            image_gallery,
            selected_path,
            status_display,
            btn_prev,
            btn_next,
            review_col,
            recommendations_col,
            
            # Groups
            prompt_input_group,
            panel_prompts_group,
        ]
        for pgrp in panel_groups:
            output_components.append(pgrp)
        for tb in panel_inputs:
            output_components.append(tb)
        
        btn_prev.click(prev_scene, inputs=[current_index], outputs=output_components)
        btn_next.click(next_scene, inputs=[current_index], outputs=output_components)
        btn_regen.click(regenerate_image, inputs=[current_index, prompt_input], outputs=output_components)
        btn_approve.click(approve_image, inputs=[current_index, selected_path], outputs=output_components)
        
        # Wire panel buttons
        for i in range(4):
            def make_click_handler(p_idx):
                panel_regen_btns[p_idx].click(
                    fn=lambda idx, p_prompt: regenerate_panel(idx, p_prompt, p_idx),
                    inputs=[current_index, panel_inputs[p_idx]],
                    outputs=output_components
                )
            make_click_handler(i)
        
        image_gallery.select(on_gallery_select, inputs=[current_index], outputs=[image_display, selected_path])
        btn_save_ambient.click(save_ambients, inputs=ambient_dropdowns, outputs=[save_status, btn_save_ambient])
        for dd in ambient_dropdowns:
            dd.change(on_dropdown_change, inputs=[], outputs=[btn_save_ambient, save_status])
            
        sample_selector.change(load_sample_audio, inputs=[sample_selector], outputs=[audio_player])
        
        app.load(get_scene_state, inputs=[current_index], outputs=output_components)
        
    print_info("Gradio UI running. Close the browser tab and press Ctrl+C in this terminal when finished reviewing all images.")
    # Allow Gradio to serve files from the project directory and the ambient library
    allowed = [str(Path(project_dir).resolve())]
    if config.ambient_dir:
        allowed.append(str(Path(config.ambient_dir).resolve()))

    try:
        app.launch(prevent_thread_lock=False, inbrowser=True, quiet=True, allowed_paths=allowed)
    except KeyboardInterrupt:
        print_info("Gradio UI closed by user.")
