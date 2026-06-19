"""Dataclasses representing the parsed structure of a book.

These models are the output of Stage 2 (parsing) and capture the full
hierarchical text content: Book → Chapter → Paragraph.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Paragraph:
    """A single paragraph of body text.

    Attributes:
        text: The raw paragraph text, whitespace-normalised.
        is_dialogue: Whether this paragraph is (or contains) dialogue.
        speaker: Detected speaker name, if dialogue attribution was resolved.
    """

    text: str
    is_dialogue: bool = False
    speaker: str | None = None

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary representation."""
        return {
            "text": self.text,
            "is_dialogue": self.is_dialogue,
            "speaker": self.speaker,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Paragraph:
        """Reconstruct a ``Paragraph`` from a dictionary.

        Args:
            data: Dictionary with keys matching the dataclass fields.

        Returns:
            A new ``Paragraph`` instance.
        """
        return cls(
            text=data["text"],
            is_dialogue=data.get("is_dialogue", False),
            speaker=data.get("speaker"),
        )


@dataclass
class Chapter:
    """A detected chapter containing ordered paragraphs.

    Attributes:
        index: Zero-based chapter index within the book.
        title: Chapter title (e.g. ``"Chapter 1: The Beginning"``).
        paragraphs: Ordered list of paragraphs in this chapter.
    """

    index: int
    title: str
    paragraphs: list[Paragraph] = field(default_factory=list)

    # -- derived properties ---------------------------------------------------

    @property
    def word_count(self) -> int:
        """Total word count across all paragraphs in this chapter."""
        return sum(len(p.text.split()) for p in self.paragraphs)

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary representation."""
        return {
            "index": self.index,
            "title": self.title,
            "paragraphs": [p.to_dict() for p in self.paragraphs],
            "word_count": self.word_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Chapter:
        """Reconstruct a ``Chapter`` from a dictionary.

        Args:
            data: Dictionary with keys matching the dataclass fields.
                  The ``word_count`` key is ignored (computed property).

        Returns:
            A new ``Chapter`` instance.
        """
        return cls(
            index=data["index"],
            title=data["title"],
            paragraphs=[
                Paragraph.from_dict(p) for p in data.get("paragraphs", [])
            ],
        )


@dataclass
class Book:
    """Full parsed representation of a book.

    Attributes:
        title: Book title extracted or supplied by the user.
        author: Author name (defaults to ``"Unknown"``).
        chapters: Ordered list of chapters.
        source_format: Original file format (``"pdf"``, ``"epub"``, ``"txt"``).
        source_file: Absolute path to the original source file.
    """

    title: str
    author: str
    chapters: list[Chapter] = field(default_factory=list)
    source_format: str = ""
    source_file: str = ""

    # -- derived properties ---------------------------------------------------

    @property
    def total_words(self) -> int:
        """Total word count across every chapter."""
        return sum(ch.word_count for ch in self.chapters)

    @property
    def total_chapters(self) -> int:
        """Number of chapters in the book."""
        return len(self.chapters)

    @property
    def total_paragraphs(self) -> int:
        """Total paragraph count across every chapter."""
        return sum(len(ch.paragraphs) for ch in self.chapters)

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary representation."""
        return {
            "title": self.title,
            "author": self.author,
            "chapters": [ch.to_dict() for ch in self.chapters],
            "source_format": self.source_format,
            "source_file": self.source_file,
            "total_words": self.total_words,
            "total_chapters": self.total_chapters,
            "total_paragraphs": self.total_paragraphs,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Book:
        """Reconstruct a ``Book`` from a dictionary.

        Args:
            data: Dictionary with keys matching the dataclass fields.
                  Computed properties (``total_words``, etc.) are ignored.

        Returns:
            A new ``Book`` instance.
        """
        return cls(
            title=data["title"],
            author=data.get("author", "Unknown"),
            chapters=[
                Chapter.from_dict(ch) for ch in data.get("chapters", [])
            ],
            source_format=data.get("source_format", ""),
            source_file=data.get("source_file", ""),
        )
