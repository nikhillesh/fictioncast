"""Rich console logging setup for the FictionCast pipeline.

Provides a shared ``Console`` instance, pre-styled helpers for banners,
stage headers, status messages, cost displays, and a reusable progress bar.
"""
from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from fictioncast import __version__

# ---------------------------------------------------------------------------
# Module-level console (writes to stderr so stdout stays clean for piping)
# ---------------------------------------------------------------------------
console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

_BANNER_ART = r"""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ███████╗██╗ ██████╗████████╗██╗ ██████╗ ███╗   ██╗        ║
║   ██╔════╝██║██╔════╝╚══██╔══╝██║██╔═══██╗████╗  ██║        ║
║   █████╗  ██║██║        ██║   ██║██║   ██║██╔██╗ ██║        ║
║   ██╔══╝  ██║██║        ██║   ██║██║   ██║██║╚██╗██║        ║
║   ██║     ██║╚██████╗   ██║   ██║╚██████╔╝██║ ╚████║        ║
║   ╚═╝     ╚═╝ ╚═════╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝        ║
║                                                              ║
║    ██████╗ █████╗ ███████╗████████╗                          ║
║   ██╔════╝██╔══██╗██╔════╝╚══██╔══╝                          ║
║   ██║     ███████║███████╗   ██║                              ║
║   ██║     ██╔══██║╚════██║   ██║                              ║
║   ╚██████╗██║  ██║███████║   ██║                              ║
║    ╚═════╝╚═╝  ╚═╝╚══════╝   ╚═╝                              ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


def print_banner() -> None:
    """Display a premium styled FictionCast banner with version info."""
    # Build gradient-coloured ASCII art
    lines = _BANNER_ART.strip().splitlines()
    gradient_colors = [
        "#a855f7",  # purple-500
        "#9333ea",  # purple-600
        "#7c3aed",  # violet-600
        "#6d28d9",  # violet-700
        "#5b21b6",  # violet-800
        "#4c1d95",  # violet-900
        "#6d28d9",
        "#7c3aed",
        "#8b5cf6",  # violet-500
        "#a78bfa",  # violet-400
        "#c084fc",  # purple-400
        "#a855f7",
        "#9333ea",
        "#7c3aed",
        "#6d28d9",
        "#5b21b6",
        "#6d28d9",
        "#7c3aed",
    ]

    art = Text()
    for idx, line in enumerate(lines):
        color = gradient_colors[idx % len(gradient_colors)]
        art.append(line + "\n", style=f"bold {color}")

    tagline = Text()
    tagline.append("  ✨ ", style="bold yellow")
    tagline.append("Automated Audiobook Video Generator", style="bold bright_white")
    tagline.append("  ✨\n", style="bold yellow")
    tagline.append(f"  v{__version__}", style="dim bright_white")

    combined = Text()
    combined.append_text(art)
    combined.append("\n")
    combined.append_text(tagline)

    panel = Panel(
        combined,
        border_style="bright_magenta",
        padding=(1, 2),
        expand=False,
    )
    console.print(panel)


# ---------------------------------------------------------------------------
# Stage header
# ---------------------------------------------------------------------------


def print_stage_header(stage_num: int, stage_name: str) -> None:
    """Print a styled pipeline stage header.

    Renders something like::

        ━━━ Stage 1: PDF Ingestion ━━━

    Args:
        stage_num: Integer stage number (1-6).
        stage_name: Human-readable name for this stage.
    """
    rule_text = f" Stage {stage_num}: {stage_name} "
    console.print()
    console.rule(
        f"[bold bright_cyan]{rule_text}[/bold bright_cyan]",
        style="bright_cyan",
        characters="━",
    )
    console.print()


# ---------------------------------------------------------------------------
# Status messages
# ---------------------------------------------------------------------------


def print_success(message: str) -> None:
    """Print a green success message with a checkmark.

    Args:
        message: The success description.
    """
    console.print(f"  [bold green]✔[/bold green]  {message}")


def print_warning(message: str) -> None:
    """Print a yellow warning message.

    Args:
        message: The warning description.
    """
    console.print(f"  [bold yellow]⚠[/bold yellow]  {message}")


def print_error(message: str) -> None:
    """Print a red error message with an X mark.

    Args:
        message: The error description.
    """
    console.print(f"  [bold red]✘[/bold red]  {message}")


def print_info(message: str) -> None:
    """Print a blue informational message.

    Args:
        message: The informational text.
    """
    console.print(f"  [bold blue]ℹ[/bold blue]  {message}")


# ---------------------------------------------------------------------------
# Cost display
# ---------------------------------------------------------------------------


def print_cost(label: str, cost: float) -> None:
    """Display a formatted cost line.

    Renders like::

        💰 Scene splitting: $0.42

    Args:
        label: Description of what the cost is for.
        cost: Dollar amount.
    """
    console.print(f"  💰 {label}: [bold green]${cost:.2f}[/bold green]")


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------


def create_progress() -> Progress:
    """Create a pre-configured ``rich.progress.Progress`` bar.

    The returned progress instance includes:
        - A spinner
        - Task description
        - Bar column
        - M/N completion count
        - Percentage
        - Elapsed and remaining time

    Returns:
        A ``Progress`` instance ready for use as a context manager.
    """
    return Progress(
        SpinnerColumn("dots", style="bright_magenta"),
        TextColumn("[bold bright_white]{task.description}"),
        BarColumn(bar_width=35, style="dim", complete_style="bright_magenta", finished_style="green"),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        expand=False,
    )
