"""LLM provider abstraction for scene splitting.

Provides a base class and concrete implementations for using large language
models to split book chapters into individual scenes with metadata.

Implementations:
    - ``OpenAILLM``: Real GPT-4o calls via the OpenAI Python SDK.
    - ``MockLLM``: Heuristic paragraph-grouping for offline testing.

Usage::

    from fictioncast.providers.llm import create_llm_provider

    llm = create_llm_provider("openai", model="gpt-4o")
    scenes = llm.split_scenes(chapter_text, chapter_index=0, chapter_title="Prologue")
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from textwrap import dedent

from rich.console import Console

log = logging.getLogger(__name__)
console = Console()

# ---------------------------------------------------------------------------
# Pricing constants (USD per 1 M tokens) — updated for GPT-4o as of 2025
# ---------------------------------------------------------------------------
_GPT4O_INPUT_COST_PER_M = 2.50
_GPT4O_OUTPUT_COST_PER_M = 10.00

# Granularity → approximate words-per-scene target
_GRANULARITY_MAP: dict[str, tuple[int, int]] = {
    "fine": (150, 300),
    "medium": (300, 600),
    "coarse": (600, 1000),
}

# Rotating mood palette used by MockLLM
_MOCK_MOODS = [
    "tense", "reflective", "joyful", "melancholic", "suspenseful",
    "romantic", "ominous", "peaceful", "chaotic", "mysterious",
]


def _get_continuity_context(
    scene: dict,
    characters_bible: dict | None = None,
    landmarks_bible: dict | None = None,
    items_bible: dict | None = None,
    environment_bible: dict | None = None,
) -> str:
    context_parts = []
    
    # Characters matching
    scene_chars = scene.get("characters", [])
    if characters_bible and scene_chars:
        char_details = []
        for char in scene_chars:
            for name, desc_dict in characters_bible.items():
                if name.lower() in char.lower() or char.lower() in name.lower():
                    desc = desc_dict.get("description", "")
                    if desc:
                        char_details.append(f"- Character {char}: {desc}")
        if char_details:
            context_parts.append("Character Visual Details:\n" + "\n".join(char_details))
            
    # Landmarks matching
    loc = scene.get("location", "")
    scene_text = scene.get("text", "")
    if landmarks_bible:
        matched_landmarks = []
        for name, desc_dict in landmarks_bible.items():
            if name.lower() in loc.lower() or name.lower() in scene_text.lower():
                desc = desc_dict.get("description", "")
                if desc:
                    matched_landmarks.append(f"- Landmark {name}: {desc}")
        if matched_landmarks:
            context_parts.append("Landmark Visual Details:\n" + "\n".join(matched_landmarks))
            
    # Items matching
    if items_bible:
        matched_items = []
        key_visuals = scene.get("key_visuals", [])
        key_visuals_text = " ".join(key_visuals)
        for name, desc_dict in items_bible.items():
            if name.lower() in scene_text.lower() or name.lower() in key_visuals_text.lower():
                desc = desc_dict.get("description", "")
                if desc:
                    matched_items.append(f"- Key Item {name}: {desc}")
        if matched_items:
            context_parts.append("Item Visual Details:\n" + "\n".join(matched_items))
            
    # Environment matching
    mood = scene.get("mood", "")
    time_of_day = scene.get("time_of_day", "")
    if environment_bible:
        matched_env = []
        for name, desc_dict in environment_bible.items():
            desc = desc_dict.get("description", "")
            if not desc:
                continue
            if (name.lower() in scene_text.lower() or 
                name.lower() in mood.lower() or 
                name.lower() in time_of_day.lower()):
                matched_env.append(f"- Environment {name}: {desc}")
        if matched_env:
            context_parts.append("Environment Visual Details:\n" + "\n".join(matched_env))
            
    return "\n\n".join(context_parts)


# ═══════════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════════

class LLMProvider(ABC):
    """Abstract base class for LLM-backed scene splitting."""

    @abstractmethod
    def split_scenes(
        self,
        chapter_text: str,
        chapter_index: int,
        chapter_title: str,
        granularity: str = "medium",
        ambient_tracks: list[str] | None = None,
    ) -> list[dict]:
        """Split *chapter_text* into a list of scene dictionaries.

        Args:
            chapter_text: Full text of a single chapter.
            chapter_index: Zero-based chapter ordinal.
            chapter_title: Human-readable chapter title.
            granularity: One of ``fine``, ``medium``, ``coarse``.

        Returns:
            A list of dicts, each with keys: ``title``, ``location``,
            ``time_of_day``, ``mood``, ``characters``, ``key_visuals``,
            ``text``.
        """

    @abstractmethod
    def generate_image_prompt(self, scene: dict, style_profile: str = "", characters_bible: dict = None) -> str:
        """Generate a focused image prompt for a scene.
        
        Args:
            scene: Scene metadata dictionary.
            style_profile: Global style profile string.
            characters_bible: Optional character bible mapping names to visual descriptions.
            
        Returns:
            The generated image prompt.
        """

    @abstractmethod
    def generate_panel_prompts(
        self,
        scene: dict,
        style_profile: str = "",
        characters_bible: dict = None,
        landmarks_bible: dict = None,
        items_bible: dict = None,
        environment_bible: dict = None,
    ) -> dict:
        """Split scene narration text into panel beats and generate visual prompts.

        Returns:
            Dict with keys "layout_type", "panels", "single_prompt".
        """

    @abstractmethod
    def get_cost(self) -> float:
        """Return total USD cost accrued across all calls so far."""

    @abstractmethod
    def reset_cost(self) -> None:
        """Reset the internal cost accumulator to zero."""


# ═══════════════════════════════════════════════════════════════════════════
# OpenAI implementation
# ═══════════════════════════════════════════════════════════════════════════

class OpenAILLM(LLMProvider):
    """Scene splitter backed by OpenAI's chat completions API.

    Args:
        model: Model identifier (default ``gpt-4o``).
        temperature: Sampling temperature (default ``0.3``).
        max_retries: Number of retries on transient API errors.
        api_key: Optional API key; falls back to ``OPENAI_API_KEY`` env var.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.3,
        max_retries: int = 3,
        api_key: str | None = None,
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAILLM. "
                "Install it with: pip install openai>=1.70.0"
            ) from exc

        kwargs: dict = {}
        if api_key is not None:
            kwargs["api_key"] = api_key

        self._client = openai.OpenAI(**kwargs)
        self._model = model
        self._temperature = temperature
        self._max_retries = max_retries

        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0

    # ------------------------------------------------------------------
    # Cost helpers
    # ------------------------------------------------------------------

    def get_cost(self) -> float:
        """Return estimated USD cost so far (GPT-4o pricing)."""
        input_cost = (self._total_input_tokens / 1_000_000) * _GPT4O_INPUT_COST_PER_M
        output_cost = (self._total_output_tokens / 1_000_000) * _GPT4O_OUTPUT_COST_PER_M
        return input_cost + output_cost

    def reset_cost(self) -> None:
        """Zero the token counters."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    # ------------------------------------------------------------------
    # Scene splitting
    # ------------------------------------------------------------------

    def _build_system_prompt(self, granularity: str) -> str:
        lo, hi = _GRANULARITY_MAP.get(granularity, _GRANULARITY_MAP["medium"])
        return dedent(f"""\
            You are a literary analyst specializing in narrative structure.

            ## Task
            You are given a list of numbered paragraphs in a chapter, format: [Paragraph X] followed by the paragraph text.
            Your task is to split the chapter into discrete, contiguous **scenes** by grouping these paragraphs.
            A scene boundary occurs when ANY of the following happens:
            - The physical **location** changes.
            - A significant **time jump** occurs (hours, days, flashback).
            - A major **character entrance or exit** alters the dynamics.
            - The narrative **perspective or point-of-view** shifts.

            ## Granularity
            Target approximately **{lo}–{hi} words per scene**. Prefer natural
            narrative break-points over hitting an exact word count.

            ## Output format
            Return ONLY a JSON object with a single key "scenes" whose value
            is a JSON array. Each element is an object with exactly these keys:
            - "title"                 (str)  — a short evocative title for the scene.
            - "location"              (str)  — where the scene takes place.
            - "time_of_day"           (str)  — morning / afternoon / evening / night / dawn / dusk / unknown.
            - "mood"                  (str)  — one-word emotional tone (e.g. tense, peaceful, ominous).
            - "characters"            (list[str]) — names of characters present in the scene.
            - "key_visuals"           (list[str]) — 3-5 brief visual elements suitable for image generation.
            - "ambient_tracks"        (list[str]) — up to 3 filenames chosen from the Available Ambient Tracks list (if provided) that can be layered together for this scene. Leave empty if silence is better.
            - "recommended_ambient"   (list[str]) — up to 3 descriptive names of IDEAL ambient audio tracks that you think would fit this scene perfectly when layered (e.g., ["heavy rain", "tavern chatter"]), REGARDLESS of what is in the Available list.
            - "start_paragraph_index" (int)  — the 0-based index of the first paragraph of this scene (inclusive).
            - "end_paragraph_index"   (int)  — the 0-based index of the last paragraph of this scene (inclusive).

            ## Rules
            - The first scene must start at start_paragraph_index = 0.
            - The last scene must end at the index of the very last paragraph in the chapter.
            - Every paragraph in the chapter must belong to exactly one scene. Do not omit or skip any paragraphs.
            - Paragraph ranges must be contiguous and sequential (e.g., 0 to 5, 6 to 11, 12 to 18...).
            - Do NOT return the actual text of the paragraphs in the JSON output. Only specify the start and end indices.

            Do NOT include any commentary, markdown fencing, or text outside the JSON.
        """)

    def split_scenes(
        self,
        chapter_text: str,
        chapter_index: int,
        chapter_title: str,
        granularity: str = "medium",
        ambient_tracks: list[str] | None = None,
    ) -> list[dict]:
        """Call GPT-4o to split a chapter into scenes.

        Args:
            chapter_text: Full chapter text.
            chapter_index: Zero-based chapter ordinal.
            chapter_title: Chapter title for context.
            granularity: ``fine``, ``medium``, or ``coarse``.

        Returns:
            List of scene dicts.

        Raises:
            RuntimeError: If the API call fails after all retries.
            ValueError: If the response cannot be parsed as valid scene JSON.
        """
        import openai as _openai

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", chapter_text) if p.strip()]

        system_prompt = self._build_system_prompt(granularity)
        user_prompt = (
            f"Chapter {chapter_index + 1}: {chapter_title}\n\n"
        )
        if ambient_tracks:
            user_prompt += f"Available Ambient Tracks: {', '.join(ambient_tracks)}\n\n"
            
        user_prompt += "Numbered Paragraphs in this chapter:\n\n"
        for idx, para in enumerate(paragraphs):
            user_prompt += f"[Paragraph {idx}]\n{para}\n\n"

        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                log.info(
                    "OpenAI scene-split request (attempt %d/%d, model=%s)",
                    attempt, self._max_retries, self._model,
                )
                response = self._client.chat.completions.create(
                    model=self._model,
                    temperature=self._temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )

                # Track tokens
                usage = response.usage
                if usage is not None:
                    self._total_input_tokens += usage.prompt_tokens
                    self._total_output_tokens += usage.completion_tokens

                raw = response.choices[0].message.content
                if raw is None:
                    raise ValueError("OpenAI returned an empty response body.")

                return self._parse_response(raw, paragraphs)

            except (
                _openai.APIConnectionError,
                _openai.RateLimitError,
                _openai.APIStatusError,
            ) as exc:
                last_error = exc
                wait = 2 ** attempt  # 2, 4, 8 …
                log.warning(
                    "OpenAI API error (attempt %d/%d): %s — retrying in %ds",
                    attempt, self._max_retries, exc, wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"OpenAI scene-split failed after {self._max_retries} attempts: {last_error}"
        )

    def generate_image_prompt(self, scene: dict, style_profile: str = "", characters_bible: dict = None) -> str:
        """Use GPT-4o to transform scene metadata into an image generation prompt."""
        import openai as _openai

        system_prompt = dedent("""\
            You are an expert prompt engineer for DALL-E 3 and Stable Diffusion.
            Your task is to take scene metadata from a story and convert it into a single, highly descriptive image generation prompt.
            Focus on visual elements: lighting, composition, colors, character appearance, and setting.
            Do NOT include narrative action that can't be depicted in a single frame.
            The prompt must be a single continuous paragraph. Do not use bullet points or extra text.
        """)
        
        user_prompt = f"""\
        Scene Title: {scene.get('title')}
        Location: {scene.get('location')}
        Time of Day: {scene.get('time_of_day')}
        Mood: {scene.get('mood')}
        Characters Present: {', '.join(scene.get('characters', []))}
        Key Visuals: {', '.join(scene.get('key_visuals', []))}
        """
        
        if characters_bible and scene.get('characters'):
            user_prompt += "\nCharacter Visual Guidelines:\n"
            for char in scene.get('characters', []):
                for bible_name, bible_data in characters_bible.items():
                    if bible_name.lower() in char.lower() or char.lower() in bible_name.lower():
                        desc = bible_data.get('description', '')
                        user_prompt += f"- {char}: {desc}\n"
        
        user_prompt += "\nCreate the image prompt.\n"
        
        if style_profile:
            user_prompt += f"\nEnsure this global style is heavily emphasized in the prompt: {style_profile}"

        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    temperature=0.5, # Slightly higher temperature for creativity
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )

                # Track tokens
                usage = response.usage
                if usage is not None:
                    self._total_input_tokens += usage.prompt_tokens
                    self._total_output_tokens += usage.completion_tokens

                raw = response.choices[0].message.content
                if raw is None:
                    raise ValueError("OpenAI returned an empty response body.")
                
                return raw.strip()

            except (
                _openai.APIConnectionError,
                _openai.RateLimitError,
                _openai.APIStatusError,
            ) as exc:
                last_error = exc
                wait = 2 ** attempt
                time.sleep(wait)

        raise RuntimeError(f"OpenAI image prompt generation failed: {last_error}")

    def generate_panel_prompts(
        self,
        scene: dict,
        style_profile: str = "",
        characters_bible: dict = None,
        landmarks_bible: dict = None,
        items_bible: dict = None,
        environment_bible: dict = None,
    ) -> dict:
        """Use GPT-4o to split scene narration text into panel beats and generate visual prompts."""
        import openai as _openai

        continuity_context = _get_continuity_context(
            scene, characters_bible, landmarks_bible, items_bible, environment_bible
        )

        system_prompt = dedent("""\
            You are a manga/comic layout designer and prompt engineer.
            Your task is to take a scene's text and metadata and split it into 2, 3, or 4 chronological visual beats (panels).
            
            ## Rules for Beat/Panel Splitting:
            - Split the scene narration text into contiguous, non-overlapping segments.
            - The concatenation of the text segments MUST equal the full scene narration text exactly. Do not edit, summarize, or alter the narration text segments.
            - You can choose to split the text into 2, 3, or 4 segments depending on the complexity of the scene.
            
            ## Available Layout Templates:
            Choose a layout template from this registry depending on the number of beats/panels you have split:
            - If 2 Panels:
              1. "vertical_2": Even vertical split columns.
              2. "horizontal_2_uneven_top": Two rows, top row smaller (40% top / 60% bottom).
              3. "horizontal_2_uneven_bottom": Two rows, bottom row smaller (60% top / 40% bottom).
            - If 3 Panels:
              4. "vertical_3": Three even vertical columns.
              5. "split_v_h2": Even vertical split; left column is full height, right column is split into two uneven rows (40% top / 60% bottom).
              6. "split_h2_v": Even vertical split; left column is split into two uneven rows (40% top / 60% bottom), right column is full height.
              7. "split_h_v2": Uneven horizontal split; top row is full width (40% height), bottom row (60% height) is split into two even columns.
              8. "horizontal_3_uneven": Three uneven horizontal rows (30% top / 40% middle / 30% bottom).
            - If 4 Panels:
              9. "split_h_v3": Uneven horizontal split; top row is full width (40% height), bottom row (60% height) is split into three even columns.
              10. "split_v_h3": Even vertical split; left column is full height, right column is split into three uneven rows (30% top / 40% middle / 30% bottom).
              11. "split_v2_h2": Even vertical split; left column split into two uneven rows (40% top / 60% bottom), right column split into two uneven rows (60% top / 40% bottom) forming a zigzag split.
            
            ## Rules for Panel Prompt Engineering:
            - Write a detailed visual prompt (as a single continuous paragraph) for each panel.
            - Focus on composition, character poses/expressions, camera angles, lighting, and colors.
            - Ensure style consistency across panels. Describe visual elements clearly using the continuity details provided.
            - Do not include narrative text or speech bubbles in the generated image prompts.
            
            ## Rules for Single Unified Prompt:
            - Generate a single combined prompt (`single_prompt`) describing the entire comic/manga page layout.
            - For example: "A comic book page with a vertical 2-panel layout. Left panel: [Panel 0 prompt]. Right panel: [Panel 1 prompt]."
            
            ## Output format
            Return ONLY a JSON object with exactly these keys:
            - "layout_type": (str) The name of the chosen template from the registry (e.g., "split_v_h2").
            - "panels": (list of objects)
              Each object in the array must contain:
              - "panel_index": (int) 0, 1, 2, ...
              - "text": (str) The exact narration text segment accompanying this panel.
              - "prompt": (str) The detailed visual prompt for DALL-E 3 for this panel.
            - "single_prompt": (str) The single unified prompt describing the entire comic/manga page layout.
            
            Do NOT include any commentary, markdown fencing, or text outside the JSON.
        """)

        user_prompt = f"""\
        Scene Title: {scene.get('title')}
        Location: {scene.get('location')}
        Time of Day: {scene.get('time_of_day')}
        Mood: {scene.get('mood')}
        Characters Present: {', '.join(scene.get('characters', []))}
        Key Visuals: {', '.join(scene.get('key_visuals', []))}
        
        Full Scene Narration Text to split:
        {scene.get('text', '')}
        """

        if continuity_context:
            user_prompt += f"\nVisual Continuity Details:\n{continuity_context}\n"

        if style_profile:
            user_prompt += f"\nEnsure this global style is heavily emphasized in all prompts: {style_profile}"

        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    temperature=0.5,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )

                # Track tokens
                usage = response.usage
                if usage is not None:
                    self._total_input_tokens += usage.prompt_tokens
                    self._total_output_tokens += usage.completion_tokens

                raw = response.choices[0].message.content
                if raw is None:
                    raise ValueError("OpenAI returned an empty response body.")

                data = json.loads(raw)
                # Quick validation
                if "layout_type" not in data or "panels" not in data or "single_prompt" not in data:
                    raise ValueError(f"JSON missing required keys: {data}")
                return data

            except (
                _openai.APIConnectionError,
                _openai.RateLimitError,
                _openai.APIStatusError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = exc
                wait = 2 ** attempt
                time.sleep(wait)

        raise RuntimeError(f"OpenAI generate_panel_prompts failed: {last_error}")

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_response(raw_json: str, paragraphs: list[str]) -> list[dict]:
        """Parse the JSON response into a validated list of scene dicts, reconstructing the text field.

        Args:
            raw_json: Raw JSON string from the model.
            paragraphs: List of paragraph texts.

        Returns:
            List of scene dicts with all required keys.

        Raises:
            ValueError: If the JSON is malformed or missing required fields.
        """
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to decode LLM JSON response: {exc}") from exc

        # The model should return {"scenes": [...]}, but be tolerant
        if isinstance(data, dict):
            if "scenes" in data:
                scenes = data["scenes"]
            else:
                # Maybe the model returned a single-key dict with a different name
                values = list(data.values())
                if len(values) == 1 and isinstance(values[0], list):
                    scenes = values[0]
                else:
                    raise ValueError(
                        f"Unexpected JSON structure from LLM. Keys: {list(data.keys())}"
                    )
        elif isinstance(data, list):
            scenes = data
        else:
            raise ValueError(f"Expected dict or list from LLM, got {type(data).__name__}")

        if not isinstance(scenes, list) or len(scenes) == 0:
            raise ValueError("LLM returned an empty scenes array.")

        # Extract scenes and determine indices
        parsed_scenes = []
        for idx, scene in enumerate(scenes):
            if not isinstance(scene, dict):
                raise ValueError(f"Scene {idx} is not a dict: {type(scene).__name__}")
            
            # Extract or estimate start/end indices
            try:
                start = int(scene.get("start_paragraph_index", idx))
            except (ValueError, TypeError):
                start = idx
            try:
                end = int(scene.get("end_paragraph_index", start))
            except (ValueError, TypeError):
                end = start
                
            parsed_scenes.append((start, end, scene))

        # Sort by start index to maintain chronological order
        parsed_scenes.sort(key=lambda x: x[0])

        num_paras = len(paragraphs)
        if num_paras == 0:
            return []

        required_keys = {"title", "location", "time_of_day", "mood", "characters", "key_visuals"}
        validated: list[dict] = []
        current_start = 0

        for idx, (start_val, end_val, scene_dict) in enumerate(parsed_scenes):
            missing = required_keys - scene_dict.keys()
            if missing:
                raise ValueError(
                    f"Scene {idx} ('{scene_dict.get('title', '?')}') is missing keys: {missing}"
                )

            is_last = (idx == len(parsed_scenes) - 1)
            start_idx = current_start
            
            if is_last:
                end_idx = num_paras - 1
            else:
                end_idx = max(start_idx, min(end_val, num_paras - 2))

            # Reconstruct text from paragraph indices, but fall back to raw text if indices are invalid
            # and raw text exists
            scene_paras = paragraphs[start_idx : end_idx + 1]
            reconstructed_text = "\n\n".join(scene_paras)
            
            text = scene_dict.get("text")
            if not text or not text.strip():
                text = reconstructed_text

            clean_scene = {
                "title": scene_dict.get("title", f"Scene {idx + 1}"),
                "location": scene_dict.get("location", "Unknown"),
                "time_of_day": scene_dict.get("time_of_day", "unknown"),
                "mood": scene_dict.get("mood", "neutral"),
                "characters": scene_dict.get("characters", []),
                "key_visuals": scene_dict.get("key_visuals", []),
                "ambient_tracks": scene_dict.get("ambient_tracks", []),
                "recommended_ambient": scene_dict.get("recommended_ambient", []),
                "text": text,
            }
            validated.append(clean_scene)
            current_start = end_idx + 1

        return validated


# ═══════════════════════════════════════════════════════════════════════════
# Mock implementation
# ═══════════════════════════════════════════════════════════════════════════

class MockLLM(LLMProvider):
    """Heuristic scene splitter for offline testing — no API calls.

    Splits chapters into scenes by grouping paragraphs until the target
    word count for the requested granularity is reached, then generates
    plausible placeholder metadata for each scene.
    """

    def __init__(self) -> None:
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0

    # ------------------------------------------------------------------
    # Cost helpers
    # ------------------------------------------------------------------

    def get_cost(self) -> float:
        """Return the *estimated* cost that would have been incurred."""
        input_cost = (self._total_input_tokens / 1_000_000) * _GPT4O_INPUT_COST_PER_M
        output_cost = (self._total_output_tokens / 1_000_000) * _GPT4O_OUTPUT_COST_PER_M
        return input_cost + output_cost

    def reset_cost(self) -> None:
        """Zero the mock-cost token counters."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    # ------------------------------------------------------------------
    # Scene splitting
    # ------------------------------------------------------------------

    def split_scenes(
        self,
        chapter_text: str,
        chapter_index: int,
        chapter_title: str,
        granularity: str = "medium",
        ambient_tracks: list[str] | None = None,
    ) -> list[dict]:
        """Split *chapter_text* into scenes heuristically.

        Args:
            chapter_text: Full chapter text.
            chapter_index: Zero-based chapter ordinal.
            chapter_title: Chapter title (used in mock scene titles).
            granularity: ``fine``, ``medium``, or ``coarse``.

        Returns:
            List of scene dicts with mock metadata.
        """
        lo, hi = _GRANULARITY_MAP.get(granularity, _GRANULARITY_MAP["medium"])
        target = (lo + hi) // 2

        # Estimate token counts for mock cost tracking
        word_count = len(chapter_text.split())
        estimated_tokens = int(word_count * 0.75)
        # Input = system prompt (~300 tokens) + chapter text
        self._total_input_tokens += estimated_tokens + 300
        # Output ≈ chapter text tokens + metadata overhead (~20 % extra)
        self._total_output_tokens += int(estimated_tokens * 1.2)

        paragraphs = self._split_paragraphs(chapter_text)
        groups = self._group_paragraphs(paragraphs, target)

        scenes: list[dict] = []
        for idx, group in enumerate(groups):
            text = "\n\n".join(group)
            mood = _MOCK_MOODS[idx % len(_MOCK_MOODS)]
            scene = {
                "title": f"Scene {idx + 1}: {self._generate_title(idx, chapter_title)}",
                "location": "An unknown place",
                "time_of_day": self._pick_time_of_day(idx, len(groups)),
                "mood": mood,
                "characters": ["Narrator"],
                "key_visuals": [
                    "dimly lit surroundings",
                    "a figure in the distance",
                    "shifting shadows",
                ],
                "ambient_tracks": [ambient_tracks[idx % len(ambient_tracks)]] if ambient_tracks else [],
                "recommended_ambient": [f"Mock recommended ambient {idx}"],
                "text": text,
            }
            scenes.append(scene)

        log.info(
            "MockLLM split chapter %d (%s) into %d scenes (granularity=%s)",
            chapter_index, chapter_title, len(scenes), granularity,
        )
        return scenes

    def generate_image_prompt(self, scene: dict, style_profile: str = "", characters_bible: dict = None) -> str:
        """Generate a mock image prompt."""
        # Add some mock cost
        self._total_input_tokens += 100
        self._total_output_tokens += 50
        
        chars = ", ".join(scene.get("characters", []))
        loc = scene.get("location", "Unknown location")
        mood = scene.get("mood", "neutral")
        
        prompt = f"A {mood} scene set in {loc} featuring {chars}. "
        prompt += ", ".join(scene.get("key_visuals", []))
        if style_profile:
            prompt += f". Style: {style_profile}"
            
        return prompt

    def generate_panel_prompts(
        self,
        scene: dict,
        style_profile: str = "",
        characters_bible: dict = None,
        landmarks_bible: dict = None,
        items_bible: dict = None,
        environment_bible: dict = None,
    ) -> dict:
        """Mock version of panel prompts generation with differentiated per-panel prompts."""
        import re as _re
        self._total_input_tokens += 150
        self._total_output_tokens += 100

        text    = scene.get("text", "")
        title   = scene.get("title", "the scene")
        loc     = scene.get("location", "")
        mood    = scene.get("mood", "")
        chars   = scene.get("characters", [])
        style   = style_profile or "cinematic, dramatic lighting, highly detailed, 4K"

        # Split scene text into two distinct sub-sections by sentence boundary.
        raw = [s.strip() for s in _re.split(r'(?<=[.!?])\s+', text) if s.strip()]
        if not raw:
            raw = [text]

        mid = max(1, len(raw) // 2)
        sub_texts = [" ".join(raw[:mid]), " ".join(raw[mid:]) or " ".join(raw)]

        def _visual_prompt(sub: str, panel_num: int) -> str:
            """Build a concrete visual prompt from a text sub-section."""
            # Take the first full sentence as the primary visual anchor
            first = _re.split(r'(?<=[.!?])', sub)[0].strip()
            if not first:
                first = sub[:120].strip()
            parts = []
            # Primary visual description from narrative
            parts.append(f"Comic book panel {panel_num}: {first}")
            if loc:
                parts.append(f"Setting: {loc}")
            if mood:
                parts.append(f"Mood: {mood}")
            if chars:
                parts.append(f"Characters present: {', '.join(chars[:3])}")
            parts.append(f"Style: {style}")
            # Add directional guidance so subject is centred and not cropped
            parts.append("Keep all important subjects and text away from the very top and bottom edges.")
            return ". ".join(parts)

        layout_type = "vertical_2"
        panels = [
            {
                "panel_index": i,
                "text": sub_texts[i],
                "prompt": _visual_prompt(sub_texts[i], i + 1),
            }
            for i in range(2)
        ]

        return {
            "layout_type": layout_type,
            "panels": panels,
            "single_prompt": (
                f"A comic book page in {layout_type} layout. "
                f"Left panel: {panels[0]['prompt']}. "
                f"Right panel: {panels[1]['prompt']}."
            ),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_paragraphs(text: str) -> list[str]:
        """Split text into non-empty paragraphs."""
        raw = re.split(r"\n\s*\n", text.strip())
        return [p.strip() for p in raw if p.strip()]

    @staticmethod
    def _group_paragraphs(paragraphs: list[str], target_words: int) -> list[list[str]]:
        """Group paragraphs into chunks of roughly *target_words* each.

        Ensures at least one group is returned even for very short text,
        and never leaves a dangling group with less than 25 % of the target.
        """
        if not paragraphs:
            return [["[empty chapter]"]]

        groups: list[list[str]] = []
        current_group: list[str] = []
        current_words = 0

        for para in paragraphs:
            para_words = len(para.split())
            current_group.append(para)
            current_words += para_words

            if current_words >= target_words:
                groups.append(current_group)
                current_group = []
                current_words = 0

        # Handle leftover paragraphs
        if current_group:
            # If the leftover is very short and there's a previous group,
            # merge it into the last group to avoid tiny trailing scenes.
            if groups and current_words < target_words * 0.25:
                groups[-1].extend(current_group)
            else:
                groups.append(current_group)

        return groups

    @staticmethod
    def _generate_title(scene_index: int, chapter_title: str) -> str:
        """Return a placeholder scene title."""
        suffixes = [
            "The Beginning", "Rising Action", "A Turning Point",
            "Conflict", "Discovery", "Revelation", "The Aftermath",
            "Confrontation", "Resolution", "The Departure",
        ]
        return suffixes[scene_index % len(suffixes)]

    @staticmethod
    def _pick_time_of_day(scene_index: int, total_scenes: int) -> str:
        """Pick a plausible time-of-day for a scene based on its position."""
        progression = ["morning", "afternoon", "evening", "night"]
        if total_scenes <= 1:
            return "afternoon"
        fraction = scene_index / max(total_scenes - 1, 1)
        slot = int(fraction * (len(progression) - 1))
        return progression[slot]


# ═══════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════

def create_llm_provider(provider: str = "openai", **kwargs) -> LLMProvider:
    """Instantiate an LLM provider by name.

    Args:
        provider: ``"openai"`` or ``"mock"``.
        **kwargs: Forwarded to the provider constructor.

    Returns:
        A concrete ``LLMProvider`` instance.

    Raises:
        ValueError: If *provider* is not recognised.
    """
    provider_lower = provider.strip().lower()
    if provider_lower == "openai":
        return OpenAILLM(**kwargs)
    if provider_lower == "mock":
        return MockLLM()
    raise ValueError(
        f"Unknown LLM provider '{provider}'. Choose from: openai, mock"
    )
