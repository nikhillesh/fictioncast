"""Dataclasses representing scenes derived from a parsed book.

These models are the output of Stage 3 (scene splitting) and capture the
visual / narrative units that drive TTS and image generation.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Scene:
    """A single narrative scene extracted from a chapter.

    Attributes:
        scene_id: Unique identifier, e.g. ``"scene_001"``.
        chapter_index: Zero-based index of the source chapter.
        title: Short descriptive title for this scene.
        location: Where the scene takes place (e.g. ``"castle courtyard"``).
        time_of_day: Narrative time (``"morning"``, ``"night"``, etc.).
        mood: Dominant emotional tone (``"tense"``, ``"romantic"``, etc.).
        characters: Names of characters present in the scene.
        key_visuals: Short phrases describing important visual elements.
        text: Full narrative text for this scene (used for TTS).
    """

    scene_id: str
    chapter_index: int
    title: str
    location: str
    time_of_day: str
    mood: str
    characters: list[str] = field(default_factory=list)
    key_visuals: list[str] = field(default_factory=list)
    ambient_tracks: list[str] = field(default_factory=list)
    recommended_ambient: list[str] = field(default_factory=list)
    text: str = ""

    # -- derived properties ---------------------------------------------------

    @property
    def word_count(self) -> int:
        """Word count of the scene text."""
        return len(self.text.split()) if self.text else 0

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary representation."""
        return {
            "scene_id": self.scene_id,
            "chapter_index": self.chapter_index,
            "title": self.title,
            "location": self.location,
            "time_of_day": self.time_of_day,
            "mood": self.mood,
            "characters": self.characters,
            "key_visuals": self.key_visuals,
            "ambient_tracks": self.ambient_tracks,
            "recommended_ambient": self.recommended_ambient,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        """Recreate a Scene from a dictionary.

        Args:
            data: Parsed JSON data.

        Returns:
            A new Scene instance.
        """
        return cls(
            scene_id=data["scene_id"],
            chapter_index=data["chapter_index"],
            title=data["title"],
            location=data["location"],
            time_of_day=data["time_of_day"],
            mood=data["mood"],
            characters=data.get("characters", []),
            key_visuals=data.get("key_visuals", []),
            ambient_tracks=data.get("ambient_tracks", []),
            recommended_ambient=data.get("recommended_ambient", []),
            text=data.get("text", ""),
        )


@dataclass
class SceneList:
    """Container holding all scenes extracted from a book.

    Attributes:
        book_title: Title of the source book.
        total_scenes: Total number of scenes in this list.
        scenes: Ordered list of ``Scene`` objects.
    """

    book_title: str
    total_scenes: int
    scenes: list[Scene] = field(default_factory=list)

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary representation."""
        return {
            "book_title": self.book_title,
            "total_scenes": self.total_scenes,
            "scenes": [s.to_dict() for s in self.scenes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> SceneList:
        """Reconstruct a ``SceneList`` from a dictionary.

        Args:
            data: Dictionary with keys matching the dataclass fields.

        Returns:
            A new ``SceneList`` instance.
        """
        scenes = [Scene.from_dict(s) for s in data.get("scenes", [])]
        return cls(
            book_title=data["book_title"],
            total_scenes=data.get("total_scenes", len(scenes)),
            scenes=scenes,
        )
