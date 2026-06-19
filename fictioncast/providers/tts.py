"""TTS provider abstraction for audio narration.

Provides a base class and concrete implementations for text-to-speech
conversion, producing MP3 files that represent narrated audiobook scenes.

Implementations:
    - ``OpenAITTS``: Real TTS via the OpenAI ``audio.speech`` endpoint.
    - ``MockTTS``: Generates a tiny valid MP3 (silent frame) for offline testing.

Usage::

    from pathlib import Path
    from fictioncast.providers.tts import create_tts_provider

    tts = create_tts_provider("openai", voice="nova")
    tts.generate_speech("Hello, world!", Path("output/hello.mp3"))
"""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

from rich.console import Console

log = logging.getLogger(__name__)
console = Console()

# ---------------------------------------------------------------------------
# Pricing constants (USD per 1 M characters)
# ---------------------------------------------------------------------------
_TTS_COST_PER_M: dict[str, float] = {
    "tts-1": 15.00,
    "tts-1-hd": 30.00,
}

# OpenAI TTS hard limit per request
_TTS_CHAR_LIMIT = 4096

# ---------------------------------------------------------------------------
# Minimal valid MP3 frame — a single silent MPEG-1 Layer III frame.
#
# Frame header (4 bytes): 0xFF 0xFB 0x90 0x00
#   - sync word  = 0xFFF (12 bits)
#   - MPEG-1     = 11   (2 bits)  → MPEG version 1
#   - Layer III  = 01   (2 bits)
#   - no CRC     = 1    (1 bit)
#   - bitrate    = 1001 (4 bits)  → 128 kbps
#   - samplerate = 00   (2 bits)  → 44100 Hz
#   - padding    = 0    (1 bit)
#   - private    = 0    (1 bit)
#
# The frame body is 417 bytes total for 128 kbps / 44100 Hz.
# We zero-fill the body which produces silence.
# We repeat the frame 38 times (~1 second of silence at ~26.12 ms/frame).
# ---------------------------------------------------------------------------
_MP3_FRAME_HEADER = b"\xff\xfb\x90\x00"
_MP3_FRAME_SIZE = 417  # bytes for 128 kbps @ 44100 Hz, no padding
_MP3_SILENT_FRAME = _MP3_FRAME_HEADER + (b"\x00" * (_MP3_FRAME_SIZE - len(_MP3_FRAME_HEADER)))
_MP3_FRAMES_PER_SECOND = 38  # ≈ 44100 / 1152
_MOCK_MP3_BYTES = _MP3_SILENT_FRAME * _MP3_FRAMES_PER_SECOND  # ~1 s silence


# ═══════════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════════

class TTSProvider(ABC):
    """Abstract base class for text-to-speech providers."""

    @abstractmethod
    def generate_speech(self, text: str, output_path: Path) -> Path:
        """Convert *text* to speech and write audio to *output_path*.

        Args:
            text: The narration text to synthesise.
            output_path: Destination file path (e.g. ``scene_001.mp3``).

        Returns:
            The *output_path* on success.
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

class OpenAITTS(TTSProvider):
    """Text-to-speech via the OpenAI ``audio.speech`` endpoint.

    Handles the 4096-character-per-request limit by splitting long texts at
    sentence boundaries and concatenating the resulting MP3 chunks.

    Args:
        model: ``tts-1`` (fast) or ``tts-1-hd`` (high quality).
        voice: One of ``alloy``, ``echo``, ``fable``, ``onyx``,
               ``nova``, ``shimmer``.
        speed: Playback speed multiplier (0.25–4.0).
        output_format: Audio codec — ``mp3``, ``opus``, ``aac``, ``flac``.
        api_key: Optional API key; falls back to ``OPENAI_API_KEY`` env var.
    """

    def __init__(
        self,
        model: str = "tts-1-hd",
        voice: str = "onyx",
        speed: float = 1.0,
        output_format: str = "mp3",
        max_retries: int = 3,
        api_key: str | None = None,
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAITTS. "
                "Install it with: pip install openai>=1.70.0"
            ) from exc

        kwargs: dict = {}
        if api_key is not None:
            kwargs["api_key"] = api_key

        self._client = openai.OpenAI(**kwargs)
        self._model = model
        self._voice = voice
        self._speed = speed
        self._output_format = output_format
        self._max_retries = max_retries

        self._total_characters: int = 0

    # ------------------------------------------------------------------
    # Cost helpers
    # ------------------------------------------------------------------

    def get_cost(self) -> float:
        """Return estimated USD cost so far based on character count."""
        rate = _TTS_COST_PER_M.get(self._model, _TTS_COST_PER_M["tts-1-hd"])
        return (self._total_characters / 1_000_000) * rate

    def reset_cost(self) -> None:
        """Zero the character counter."""
        self._total_characters = 0

    # ------------------------------------------------------------------
    # Speech generation
    # ------------------------------------------------------------------

    def generate_speech(self, text: str, output_path: Path) -> Path:
        """Generate speech audio and write to *output_path*.

        If *text* exceeds the 4096-character API limit, it is split at
        sentence boundaries and each chunk is synthesised separately.
        The resulting MP3 segments are concatenated via simple binary
        append (valid for MP3 streams).

        Args:
            text: Narration text.
            output_path: File to write (parent dirs are created automatically).

        Returns:
            *output_path* after writing.

        Raises:
            RuntimeError: If the API call fails after all retries.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        chunks = self._split_text(text, _TTS_CHAR_LIMIT)

        log.info(
            "OpenAI TTS: %d chars → %d chunk(s), model=%s, voice=%s",
            len(text), len(chunks), self._model, self._voice,
        )

        # Write (or concatenate) chunk audio directly into the output file
        with open(output_path, "wb") as out_fh:
            for chunk_idx, chunk in enumerate(chunks):
                audio_bytes = self._synthesise_chunk(chunk, chunk_idx, len(chunks))
                out_fh.write(audio_bytes)
                self._total_characters += len(chunk)

        log.info("Wrote %s (%d bytes)", output_path, output_path.stat().st_size)
        return output_path

    def _synthesise_chunk(self, text: str, chunk_idx: int, total_chunks: int) -> bytes:
        """Call the OpenAI API for a single text chunk with retry.

        Args:
            text: Chunk text (must be ≤ 4096 characters).
            chunk_idx: Zero-based chunk index (for logging).
            total_chunks: Total number of chunks (for logging).

        Returns:
            Raw audio bytes.

        Raises:
            RuntimeError: After exhausting retries.
        """
        import openai as _openai

        last_error: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                log.debug(
                    "TTS chunk %d/%d, attempt %d/%d (%d chars)",
                    chunk_idx + 1, total_chunks, attempt, self._max_retries, len(text),
                )
                response = self._client.audio.speech.create(
                    model=self._model,
                    voice=self._voice,
                    speed=self._speed,
                    response_format=self._output_format,
                    input=text,
                )
                return response.content

            except (
                _openai.APIConnectionError,
                _openai.RateLimitError,
                _openai.APIStatusError,
            ) as exc:
                last_error = exc
                wait = 2 ** attempt
                log.warning(
                    "OpenAI TTS error (attempt %d/%d): %s — retrying in %ds",
                    attempt, self._max_retries, exc, wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"OpenAI TTS failed after {self._max_retries} attempts: {last_error}"
        )

    # ------------------------------------------------------------------
    # Text chunking
    # ------------------------------------------------------------------

    @staticmethod
    def _split_text(text: str, limit: int) -> list[str]:
        """Split *text* into chunks of at most *limit* characters.

        Splits preferentially at sentence boundaries (`.`, `!`, `?`
        followed by whitespace). Falls back to splitting at the nearest
        whitespace, and as a last resort splits at the hard limit.

        Args:
            text: Input text.
            limit: Maximum characters per chunk.

        Returns:
            Ordered list of text chunks whose concatenation equals *text*.
        """
        if len(text) <= limit:
            return [text]

        # Sentence-ending pattern: punctuation followed by whitespace
        _SENTENCE_END = re.compile(r'(?<=[.!?])\s+')

        chunks: list[str] = []
        remaining = text

        while remaining:
            if len(remaining) <= limit:
                chunks.append(remaining)
                break

            window = remaining[:limit]

            # Try to find the last sentence boundary within the window
            best_break = -1
            for m in _SENTENCE_END.finditer(window):
                best_break = m.start()

            if best_break > 0:
                # Split at the sentence boundary (keep punctuation, trim space)
                chunks.append(remaining[:best_break].rstrip())
                remaining = remaining[best_break:].lstrip()
                continue

            # Fallback: split at last whitespace
            space_idx = window.rfind(" ")
            if space_idx > 0:
                chunks.append(remaining[:space_idx].rstrip())
                remaining = remaining[space_idx:].lstrip()
                continue

            # Last resort: hard split
            chunks.append(remaining[:limit])
            remaining = remaining[limit:]

        return chunks


# ═══════════════════════════════════════════════════════════════════════════
# Mock implementation
# ═══════════════════════════════════════════════════════════════════════════

class MockTTS(TTSProvider):
    """Generates a tiny valid silent MP3 — no API calls required.

    The output is a ~16 KB file containing approximately 1 second of
    silence encoded as valid MPEG-1 Layer III frames. Any standard audio
    player or media library can open and decode this file.
    """

    def __init__(self) -> None:
        self._total_characters: int = 0
        # Default to tts-1-hd for mock cost estimation
        self._model: str = "tts-1-hd"

    # ------------------------------------------------------------------
    # Cost helpers
    # ------------------------------------------------------------------

    def get_cost(self) -> float:
        """Return the *estimated* cost that would have been incurred."""
        rate = _TTS_COST_PER_M.get(self._model, _TTS_COST_PER_M["tts-1-hd"])
        return (self._total_characters / 1_000_000) * rate

    def reset_cost(self) -> None:
        """Zero the character counter."""
        self._total_characters = 0

    # ------------------------------------------------------------------
    # Speech generation
    # ------------------------------------------------------------------

    def generate_speech(self, text: str, output_path: Path) -> Path:
        """Write a minimal valid silent MP3 to *output_path*.

        Args:
            text: Narration text (used only for cost estimation).
            output_path: Destination file path.

        Returns:
            *output_path* after writing.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_path.write_bytes(_MOCK_MP3_BYTES)
        self._total_characters += len(text)

        log.info(
            "MockTTS: wrote silent MP3 to %s (%d bytes, %d chars tracked)",
            output_path, len(_MOCK_MP3_BYTES), len(text),
        )
        return output_path


# ═══════════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════════

def create_tts_provider(provider: str = "openai", **kwargs) -> TTSProvider:
    """Instantiate a TTS provider by name.

    Args:
        provider: ``"openai"`` or ``"mock"``.
        **kwargs: Forwarded to the provider constructor.

    Returns:
        A concrete ``TTSProvider`` instance.

    Raises:
        ValueError: If *provider* is not recognised.
    """
    provider_lower = provider.strip().lower()
    if provider_lower == "openai":
        return OpenAITTS(**kwargs)
    if provider_lower == "mock":
        return MockTTS()
    raise ValueError(
        f"Unknown TTS provider '{provider}'. Choose from: openai, mock"
    )
