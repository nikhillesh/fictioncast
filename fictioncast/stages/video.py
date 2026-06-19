"""Stage 7: Video Assembly.

Combines TTS audio and approved images into a final MP4 video using FFmpeg.
Supports optional Ken Burns (pan/zoom) and crossfade effects.
"""
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import List

from fictioncast.config import Config
from fictioncast.utils.file_io import read_json
from fictioncast.utils.logging import print_info, print_error, create_progress
from fictioncast.stages.images import LAYOUT_REGISTRY

log = logging.getLogger(__name__)

def _get_audio_duration(audio_path: Path) -> float:
    """Get the duration of an audio file in seconds using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)
    ]
    try:
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
        return float(output)
    except Exception as e:
        log.error(f"Failed to get duration for {audio_path}: {e}")
        return 5.0  # Fallback

def make_ffmpeg_segment_expr(segments: list[dict], attr: str, trans_dur: float = 0.5) -> str:
    """Generate nested FFmpeg if-conditions for segment attributes to animate camera transitions."""
    if len(segments) == 1:
        return f"{segments[0][attr]}"
        
    min_dur = min(s["end"] - s["start"] for s in segments)
    actual_trans_dur = min(trans_dur, min_dur / 2.0)
    if actual_trans_dur < 0.1:
        actual_trans_dur = 0.0
        
    def build_nested(i: int) -> str:
        if i == len(segments) - 1:
            return f"{segments[i][attr]}"
            
        t_trans = segments[i]["end"]
        v_curr = segments[i][attr]
        v_next = segments[i+1][attr]
        
        if actual_trans_dur > 0:
            ts = t_trans - actual_trans_dur / 2
            te = t_trans + actual_trans_dur / 2
            interp_expr = f"({v_curr} + ({v_next} - {v_curr}) * (t - {ts:.3f}) / {actual_trans_dur:.3f})"
            return f"if(lt(t, {ts:.3f}), {v_curr}, if(lt(t, {te:.3f}), {interp_expr}, {build_nested(i+1)}))"
        else:
            return f"if(lt(t, {t_trans:.3f}), {v_curr}, {build_nested(i+1)})"
            
    return build_nested(0)


def run_video_assembly(project_dir: Path, config: Config) -> Path:
    """Assemble the final video from approved images and TTS audio.

    Args:
        project_dir: The project root directory.
        config: The pipeline configuration.

    Returns:
        Path to the final MP4 video.
    """
    scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
    approved_dir = project_dir / "approved"
    tts_dir = project_dir / "stage_4_tts"
    
    out_dir = project_dir / "output"
    out_dir.mkdir(exist_ok=True, parents=True)
    
    # Ensure FFmpeg is in PATH (fix for WinError 2 if installed via winget in same session)
    import shutil
    if not shutil.which("ffmpeg"):
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        winget_path = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_path.exists():
            ffmpeg_paths = list(winget_path.rglob("ffmpeg.exe"))
            if ffmpeg_paths:
                os.environ["PATH"] = str(ffmpeg_paths[0].parent) + os.pathsep + os.environ["PATH"]
                log.info(f"Dynamically added FFmpeg to PATH: {ffmpeg_paths[0].parent}")
        
        if not shutil.which("ffmpeg"):
            raise RuntimeError("FFmpeg not found in PATH. Please install FFmpeg (e.g. winget install Gyan.FFmpeg) and restart your terminal.")
            
    
    scenes_data = read_json(scenes_path).get("scenes", [])
    if not scenes_data:
        raise ValueError("No scenes found in scenes.json")
        
    book_title = read_json(scenes_path).get("book_title", "Unknown")
    safe_title = book_title.replace(" ", "_")
    final_output = out_dir / f"{safe_title}.mp4"

    # Gather assets
    clips_info = []
    print_info("Gathering media assets...")
    for scene in scenes_data:
        scene_id = scene["scene_id"]
        
        # Find audio (try with and without 'scene_' prefix)
        audio_path = tts_dir / f"scene_{scene_id}.{config.tts_output_format}"
        if not audio_path.exists():
            audio_path = tts_dir / f"{scene_id}.{config.tts_output_format}"
        if not audio_path.exists():
            log.warning(f"Audio missing for {scene_id}, skipping scene.")
            continue
            
        # Find image
        img_path = approved_dir / f"{scene_id}.png"
        if not img_path.exists():
            img_path = approved_dir / f"{scene_id}.jpg"
        if not img_path.exists():
            log.warning(f"Approved image missing for {scene_id}, skipping scene.")
            continue
            
        duration = _get_audio_duration(audio_path)
        clips_info.append({
            "scene_id": scene_id,
            "audio": audio_path,
            "image": img_path,
            "duration": duration,
            "ambient_tracks": scene.get("ambient_tracks", [])
        })

    if not clips_info:
        raise RuntimeError("No valid scene assets found to assemble.")

    print_info(f"Assembling {len(clips_info)} scenes into video...")
    
    # We will build individual scene videos first to simplify the filtergraph,
    # then concatenate them. Doing complex xfade on 50+ inputs in one command
    # often exceeds command line length limits or memory.
    
    temp_dir = project_dir / "stage_7_temp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(exist_ok=True)
    
    # Load prompts to obtain comic panel coordinates and layout decisions
    prompts_path = project_dir / "stage_5_prompts" / "prompts.json"
    prompts_data = []
    if prompts_path.exists():
        prompts_full = read_json(prompts_path)
        prompts_data = prompts_full.get("scenes", prompts_full.get("prompts", []))
    prompts_map = {p["scene_id"]: p for p in prompts_data}

    # 1. Generate individual scene clips
    scene_videos = []
    width = config.video_width
    height = config.video_height
    fps = config.video_fps
    
    with create_progress() as progress:
        task = progress.add_task("[yellow]Rendering scenes...", total=len(clips_info))
        
        for info in clips_info:
            scene_id = info["scene_id"]
            img_path = info["image"]
            audio_path = info["audio"]
            duration = info["duration"]
            
            out_clip = temp_dir / f"{scene_id}.mp4"
            scene_videos.append(out_clip)
            
            prompt_scene = prompts_map.get(scene_id, {})
            layout_type = prompt_scene.get("layout_type", "vertical_2")
            panels = prompt_scene.get("panels", [])
            
            use_pan_and_scan = (
                config.image_layout_generation_mode == "stitched"
                and len(panels) >= 2
                and layout_type in LAYOUT_REGISTRY
            )
            
            if use_pan_and_scan:
                # 1. Calculate panel durations based on word count ratios
                words_count_list = [len(p.get("text", "").split()) for p in panels]
                total_words = sum(words_count_list)
                if total_words == 0:
                    panel_durs = [duration / len(panels)] * len(panels)
                else:
                    panel_durs = [duration * (w / total_words) for w in words_count_list]
                    
                # 2. Map segments with pixel bounds and crops
                segments = []
                current_time = 0.0
                gutter = 10
                cells = LAYOUT_REGISTRY[layout_type]
                
                for idx, panel in enumerate(panels):
                    if idx >= len(cells):
                        break
                    xmin, ymin, xmax, ymax = cells[idx]
                    
                    x_start = int(xmin * width)
                    x_end = int(xmax * width)
                    y_start = int(ymin * height)
                    y_end = int(ymax * height)
                    
                    if xmin > 0: x_start += gutter // 2
                    if xmax < 1.0: x_end -= gutter // 2
                    if ymin > 0: y_start += gutter // 2
                    if ymax < 1.0: y_end -= gutter // 2
                    
                    pw = max(1, x_end - x_start)
                    ph = max(1, y_end - y_start)
                    cx = x_start + pw / 2
                    cy = y_start + ph / 2
                    
                    ch = max(ph, pw * 9 / 16)
                    cw = ch * 16 / 9
                    
                    if cw > width:
                        cw = width
                        ch = cw * 9 / 16
                    if ch > height:
                        ch = height
                        cw = ch * 16 / 9
                        
                    x = cx - cw / 2
                    y = cy - ch / 2
                    x = max(0, min(x, width - cw))
                    y = max(0, min(y, height - ch))
                    
                    p_dur = panel_durs[idx]
                    segments.append({
                        "start": current_time,
                        "end": current_time + p_dur,
                        "x": int(x),
                        "y": int(y),
                        "w": int(cw),
                        "h": int(ch)
                    })
                    current_time += p_dur
                    
                # Generate expressions
                x_expr = make_ffmpeg_segment_expr(segments, "x")
                y_expr = make_ffmpeg_segment_expr(segments, "y")
                w_expr = make_ffmpeg_segment_expr(segments, "w")
                h_expr = make_ffmpeg_segment_expr(segments, "h")
                
                vf_parts = [
                    f"crop=w='{w_expr}':h='{h_expr}':x='{x_expr}':y='{y_expr}'",
                    f"scale={width}:{height}",
                    "setsar=1"
                ]
            elif config.enable_ken_burns:
                frames = int(duration * fps)
                vf_parts = [
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                    "setsar=1",
                    f"scale=w='iw*(1+(n/{frames})*0.02)':h='ih*(1+(n/{frames})*0.02)':eval=frame:flags=bicubic",
                    f"crop=w={width}:h={height}:x='(iw-ow)/2':y='(ih-oh)/2'"
                ]
            else:
                vf_parts = [
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                    "setsar=1"
                ]

            ambient_tracks = info.get("ambient_tracks", [])
            valid_ambients = []
            for t in ambient_tracks:
                if not t: continue
                p = config.ambient_dir / t
                if p.exists():
                    valid_ambients.append(p)
                else:
                    log.warning(f"Ambient track {t} not found, skipping.")

            vf_string = ",".join(vf_parts)
            
            cmd = [
                "ffmpeg", "-y",
                "-loop", "1", "-framerate", str(fps), "-t", str(duration), "-i", str(img_path),
                "-i", str(audio_path)
            ]
            
            if valid_ambients:
                loop_keywords = ["wind", "rain", "river", "bird", "storm", "ocean", "water", "fire", "chatter"]
                
                # Add inputs
                for p in valid_ambients:
                    name_lower = p.name.lower()
                    should_loop = any(k in name_lower for k in loop_keywords)
                    if should_loop:
                        # Calculate loops dynamically to prevent FFmpeg hangs with infinite inputs and -shortest
                        amb_dur = _get_audio_duration(p)
                        if amb_dur > 0:
                            loops = int(duration / amb_dur) + 1
                        else:
                            loops = 10
                        # Limit input decoding duration to prevent decoding very long files entirely
                        cmd.extend(["-stream_loop", str(loops), "-t", str(duration), "-i", str(p)])
                    else:
                        cmd.extend(["-t", str(duration), "-i", str(p)])
                        
                # Build amix filter
                # input 0 = video
                # input 1 = TTS audio
                # inputs 2..N+1 = ambients
                amb_filters = []
                amb_labels = []
                for idx in range(len(valid_ambients)):
                    in_idx = idx + 2
                    lbl = f"[amb{idx}]"
                    amb_filters.append(f"[{in_idx}:a]volume={config.ambient_volume}{lbl}")
                    amb_labels.append(lbl)
                    
                filter_complex = f"[0:v]{vf_string}[vout];"
                filter_complex += ";".join(amb_filters) + ";"
                
                # mix TTS with ambients
                mix_inputs = "[1:a]" + "".join(amb_labels)
                total_inputs = len(valid_ambients) + 1
                filter_complex += f"{mix_inputs}amix=inputs={total_inputs}:duration=first:dropout_transition=2:normalize=0[aout]"
                
                cmd.extend(["-filter_complex", filter_complex])
                cmd.extend(["-map", "[vout]", "-map", "[aout]"])
            else:
                cmd.extend(["-vf", vf_string])
                
            cmd.extend([
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-c:a", "aac",
                "-b:a", "192k",
                "-pix_fmt", "yuv420p",
                "-r", str(fps),
                "-shortest",
                str(out_clip)
            ])
            
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            progress.advance(task)

    # 2. Concatenate clips
    # If crossfade is enabled, we use an iterative approach or a complex filtergraph.
    # For simplicity and robust handling of many scenes, if crossfade is requested
    # we build a filtergraph for concat + xfade.
    print_info("Merging scenes into final video...")
    
    if config.enable_crossfade and len(scene_videos) > 1:
        # Complex filtergraph for xfade
        # FFMPEG xfade requires a single filtergraph.
        fade_duration = 0.5
        
        inputs = []
        for v in scene_videos:
            inputs.extend(["-i", str(v)])
            
        filter_complex = ""
        last_out = "[0:v]"
        last_aout = "[0:a]"
        
        current_offset = clips_info[0]["duration"] - fade_duration
        
        for i in range(1, len(scene_videos)):
            next_v = f"[{i}:v]"
            next_a = f"[{i}:a]"
            out_v = f"[v{i}]"
            out_a = f"[a{i}]"
            
            # xfade filter
            filter_complex += f"{last_out}{next_v}xfade=transition=fade:duration={fade_duration}:offset={current_offset}{out_v};"
            # acrossfade filter for audio
            filter_complex += f"{last_aout}{next_a}acrossfade=d={fade_duration}{out_a};"
            
            last_out = out_v
            last_aout = out_a
            current_offset += (clips_info[i]["duration"] - fade_duration)
            
        cmd = [
            "ffmpeg", "-y"
        ] + inputs + [
            "-filter_complex", filter_complex[:-1],  # remove trailing semicolon
            "-map", last_out,
            "-map", last_aout,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-c:a", "aac",
            "-b:a", "192k",
            "-pix_fmt", "yuv420p",
            str(final_output)
        ]
        
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        except subprocess.CalledProcessError as e:
            log.error(f"Crossfade concat failed: {e.stderr.decode()}")
            log.warning("Falling back to standard cut concatenation...")
            _fallback_concat(scene_videos, final_output, temp_dir)
            
    else:
        _fallback_concat(scene_videos, final_output, temp_dir)

    print_info(f"Video assembly complete! Output saved to: {final_output}")
    return final_output


def _fallback_concat(scene_videos: List[Path], final_output: Path, temp_dir: Path):
    """Simple concat demuxer fallback (no crossfades)."""
    concat_file = temp_dir / "concat.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        for vid in scene_videos:
            # ffmpeg concat file paths need special escaping or just forward slashes
            path_str = str(vid.absolute()).replace("\\", "/")
            f.write(f"file '{path_str}'\n")
            
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_file),
        "-c", "copy",
        str(final_output)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
