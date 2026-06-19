"""Configuration loading for the FictionCast pipeline.

Merges settings from three layers (later overrides earlier):
    1. Built-in defaults (hardcoded below).
    2. ``config.yaml`` on disk.
    3. CLI arguments passed at runtime.

API keys are loaded from a ``.env`` file via *python-dotenv*.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Locate project root (directory containing config.yaml / .env)
# ---------------------------------------------------------------------------

def _find_project_root() -> Path:
    """Walk upward from the package directory to find the project root.

    The root is identified by the presence of ``config.yaml`` or ``.env``.
    Falls back to the current working directory.
    """
    # Start from the directory containing this file
    anchor = Path(__file__).resolve().parent.parent
    for candidate in (anchor, Path.cwd()):
        if (candidate / "config.yaml").exists() or (candidate / ".env").exists():
            return candidate
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


# ---------------------------------------------------------------------------
# Built-in defaults
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    "mock_mode": True,
    "llm": {
        "provider": "openai",
        "model": "gpt-4o",
        "temperature": 0.3,
        "max_retries": 3,
    },
    "scene": {
        "granularity": "medium",
    },
    "tts": {
        "provider": "openai",
        "model": "tts-1-hd",
        "voice": "onyx",
        "speed": 1.0,
        "output_format": "mp3",
    },
    "image": {
        "provider": "dalle3",
        "size": "1024x1024",
        "quality": "hd",
        "style_profile": "cinematic, dramatic lighting, highly detailed, 4K",
        "layout_generation_mode": "stitched",
    },
    "characters": {},
    "landmarks": {},
    "items": {},
    "environment": {},
    "output": {
        "projects_dir": "projects",
        "video_resolution": "1920x1080",
        "video_fps": 30,
        "video_codec": "libx264",
        "audio_codec": "aac",
        "audio_bitrate": "192k",
        "crf_quality": 18,
    },
    "log_level": "INFO",
}


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Resolved pipeline configuration.

    Attributes:
        mock_mode: If ``True``, use mock AI providers (no API keys needed).
        llm_provider: LLM provider name (``openai`` or ``mock``).
        llm_model: Chat model identifier.
        llm_temperature: Sampling temperature for the LLM.
        llm_max_retries: Retry count on transient API errors.
        scene_granularity: Scene splitting density (``fine``/``medium``/``coarse``).
        tts_provider: TTS provider name (``openai`` or ``mock``).
        tts_model: TTS model identifier.
        tts_voice: Voice name for narration.
        tts_speed: Narration speed multiplier.
        tts_output_format: Audio format (``mp3``/``opus``/``aac``/``flac``).
        image_provider: Image generation provider (``openai`` or ``mock``).
        image_model: Image generation model identifier.
        image_style_profile: Default image style suffix for prompts.
        video_resolution: Output video resolution (``1920x1080``).
        video_fps: Output video framerate.
        enable_ken_burns: Whether to apply a slow zoom effect to images.
        enable_crossfade: Whether to apply cross-fade transitions between scenes.
        projects_dir: Resolved absolute path to the ``projects/`` folder.
        openai_api_key: OpenAI API key (may be ``None`` in mock mode).
        log_level: Logging verbosity.
    """

    mock_mode: bool = True

    # LLM
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.3
    llm_max_retries: int = 3

    # Scene splitting
    scene_granularity: str = "medium"

    # TTS
    tts_provider: str = "openai"
    tts_model: str = "tts-1-hd"
    tts_voice: str = "onyx"
    tts_speed: float = 1.0
    tts_output_format: str = "mp3"

    # Image (Phase 2)
    image_provider: str = "openai"
    image_model: str = "dall-e-3"
    image_style_profile: str = "cinematic, dramatic lighting, highly detailed, 4K"
    image_layout_generation_mode: str = "stitched"

    # Video Generation
    video_width: int = 1920
    video_height: int = 1080
    video_fps: int = 30
    enable_ken_burns: bool = False
    
    # Ambient Audio
    ambient_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "ambient_library")
    ambient_volume: float = 0.175
    enable_crossfade: bool = True

    # Character Bible & Continuity Registries
    characters: dict[str, dict] = field(default_factory=dict)
    landmarks: dict[str, dict] = field(default_factory=dict)
    items: dict[str, dict] = field(default_factory=dict)
    environment: dict[str, dict] = field(default_factory=dict)

    # Paths
    projects_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "projects")

    # API keys
    openai_api_key: str | None = None

    # Logging
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Check configuration for problems.

        Returns:
            List of warning/error strings. Empty means all good.
        """
        issues: list[str] = []

        if not self.mock_mode and not self.openai_api_key:
            issues.append(
                "mock_mode is False but OPENAI_API_KEY is not set. "
                "Set your key in .env or enable mock_mode in config.yaml."
            )

        if self.scene_granularity not in ("fine", "medium", "coarse"):
            issues.append(
                f"Invalid scene.granularity '{self.scene_granularity}'. "
                "Must be one of: fine, medium, coarse."
            )

        if self.tts_voice not in ("alloy", "echo", "fable", "onyx", "nova", "shimmer"):
            issues.append(
                f"Unknown tts.voice '{self.tts_voice}'. "
                "Valid options: alloy, echo, fable, onyx, nova, shimmer."
            )

        return issues

    @property
    def effective_llm_provider(self) -> str:
        """Return ``'mock'`` when mock_mode is on, otherwise the configured provider."""
        return "mock" if self.mock_mode else self.llm_provider

    @property
    def effective_tts_provider(self) -> str:
        """Return ``'mock'`` when mock_mode is on, otherwise the configured provider."""
        return "mock" if self.mock_mode else self.tts_provider

    @property
    def effective_image_provider(self) -> str:
        """Return ``'mock'`` when mock_mode is on, otherwise the configured provider."""
        return "mock" if self.mock_mode else self.image_provider


# ---------------------------------------------------------------------------
# Deep merge helper
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict.

    - Dict values are merged recursively.
    - All other types in *override* replace those in *base*.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(
    config_path: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> Config:
    """Load and merge configuration from all layers.

    Resolution order (later wins):
        1. Built-in defaults.
        2. ``config.yaml`` (from *config_path* or auto-detected).
        3. *cli_overrides* dict.

    The ``.env`` file is loaded for API key resolution regardless.

    Args:
        config_path: Optional explicit path to a YAML config file.
        cli_overrides: Optional dict of overrides from CLI flags.

    Returns:
        A fully resolved ``Config`` instance.
    """
    # Load .env for API keys
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    # Layer 1: defaults
    merged = _DEFAULTS.copy()

    # Layer 2: config.yaml
    yaml_path = config_path or (PROJECT_ROOT / "config.yaml")
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, file_cfg)

    # Layer 3: CLI overrides
    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides)

    # Resolve projects_dir to absolute
    projects_dir_raw = merged.get("output", {}).get("projects_dir", "projects")
    projects_dir = Path(projects_dir_raw)
    if not projects_dir.is_absolute():
        projects_dir = PROJECT_ROOT / projects_dir

    # Build Config
    llm = merged.get("llm", {})
    scene = merged.get("scene", {})
    tts = merged.get("tts", {})
    image = merged.get("image", {})
    output = merged.get("output", {})
    
    # Check root-level config options for Phase 2 as well, falling back to dict keys
    img_provider = merged.get("image_provider", image.get("provider", "openai"))
    img_model = merged.get("image_model", image.get("model", "dall-e-3"))
    img_style = merged.get("image_style", image.get("style_profile", _DEFAULTS["image"]["style_profile"]))
    img_layout_mode = merged.get("image_layout_generation_mode", image.get("layout_generation_mode", "stitched"))

    return Config(
        mock_mode=merged.get("mock_mode", True),
        llm_provider=llm.get("provider", "openai"),
        llm_model=llm.get("model", "gpt-4o"),
        llm_temperature=llm.get("temperature", 0.3),
        llm_max_retries=llm.get("max_retries", 3),
        scene_granularity=scene.get("granularity", "medium"),
        tts_provider=tts.get("provider", "openai"),
        tts_model=tts.get("model", "tts-1-hd"),
        tts_voice=tts.get("voice", "onyx"),
        tts_speed=tts.get("speed", 1.0),
        tts_output_format=tts.get("output_format", "mp3"),
        image_provider=img_provider,
        image_model=img_model,
        image_style_profile=img_style,
        image_layout_generation_mode=img_layout_mode,
        video_width=merged.get("video_width", output.get("video_width", 1920)),
        video_height=merged.get("video_height", output.get("video_height", 1080)),
        video_fps=merged.get("video_fps", output.get("video_fps", 30)),
        enable_ken_burns=merged.get("enable_ken_burns", False),
        ambient_volume=merged.get("ambient_volume", output.get("ambient_volume", 0.175)),
        enable_crossfade=merged.get("enable_crossfade", True),
        characters=merged.get("characters", {}),
        landmarks=merged.get("landmarks", {}),
        items=merged.get("items", {}),
        environment=merged.get("environment", {}),
        projects_dir=projects_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        log_level=merged.get("log_level", "INFO"),
    )
