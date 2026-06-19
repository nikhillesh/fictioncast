"""Command-line interface for the FictionCast pipeline.

Supports running the full pipeline, running individual stages, listing
projects, and showing project status.

Usage::

    python -m fictioncast run "path/to/book.pdf"
    python -m fictioncast run "path/to/book.pdf" --stage 1-3
    python -m fictioncast run "path/to/book.pdf" --mock
    python -m fictioncast info "projects/my_novel"
    python -m fictioncast list
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fictioncast import __version__
from fictioncast.config import load_config, PROJECT_ROOT
from fictioncast.pipeline import Pipeline, STAGE_NAMES
from fictioncast.utils.logging import (
    console,
    print_cost,
    print_error,
    print_info,
    print_success,
    print_warning,
)


def _parse_stage_range(value: str) -> tuple[int, int]:
    """Parse a stage specifier like ``'1'``, ``'2-4'``, or ``'1-3'``.

    Args:
        value: Stage range string from the CLI.

    Returns:
        ``(start, end)`` inclusive tuple.

    Raises:
        argparse.ArgumentTypeError: If the format is invalid.
    """
    value = value.strip()
    if "-" in value:
        parts = value.split("-", 1)
        try:
            start, end = int(parts[0]), int(parts[1])
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid stage range '{value}'. Use format: 1, 2, 1-3, etc."
            )
    else:
        try:
            start = end = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid stage '{value}'. Must be an integer (1-7)."
            )

    if start < 1 or end > 7 or start > end:
        raise argparse.ArgumentTypeError(
            f"Stage range {start}-{end} is out of bounds. Valid: 1-7."
        )
    return start, end


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the FictionCast CLI."""
    parser = argparse.ArgumentParser(
        prog="fictioncast",
        description=(
            "🎬 FictionCast — Automated Audiobook Video Generator\n"
            "Convert fiction ebooks into cinematic audiobook videos."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m fictioncast run book.pdf          Run full pipeline\n"
            "  python -m fictioncast run book.epub --mock   Force mock mode\n"
            "  python -m fictioncast run book.txt --stage 1-2\n"
            "  python -m fictioncast info projects/book    Show project status\n"
            "  python -m fictioncast list                  List all projects\n"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"FictionCast v{__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # -- run command --------------------------------------------------------
    run_parser = subparsers.add_parser(
        "run",
        help="Run the pipeline on an ebook file.",
        description="Process an ebook through the FictionCast pipeline.",
    )
    run_parser.add_argument(
        "book",
        type=str,
        help="Path to the ebook file (.pdf, .epub, or .txt).",
    )
    run_parser.add_argument(
        "--stage",
        type=_parse_stage_range,
        default=None,
        metavar="N or N-M",
        help="Run only specific stages (e.g. 1, 2-7). Default: all (1-7).",
    )
    run_parser.add_argument(
        "--mock",
        action="store_true",
        default=None,
        help="Force mock mode (no API calls).",
    )
    run_parser.add_argument(
        "--no-mock",
        action="store_true",
        default=None,
        help="Force live mode (requires API key in .env).",
    )
    run_parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to a custom config.yaml file.",
    )

    # -- info command -------------------------------------------------------
    info_parser = subparsers.add_parser(
        "info",
        help="Show status of a book project.",
        description="Display metadata and pipeline progress for a project.",
    )
    info_parser.add_argument(
        "project",
        type=str,
        help="Path to the project directory (e.g. projects/my_novel).",
    )

    # -- list command -------------------------------------------------------
    subparsers.add_parser(
        "list",
        help="List all book projects.",
        description="List all projects in the projects/ directory.",
    )

    return parser


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _cmd_run(args: argparse.Namespace) -> int:
    """Handle the ``run`` command."""
    # Resolve book path
    book_path = Path(args.book)
    if not book_path.is_absolute():
        book_path = Path.cwd() / book_path
    book_path = book_path.resolve()

    if not book_path.exists():
        print_error(f"File not found: {book_path}")
        return 1

    if book_path.suffix.lower() not in (".pdf", ".epub", ".txt"):
        print_error(
            f"Unsupported format: {book_path.suffix}\n"
            "  Supported: .pdf, .epub, .txt"
        )
        return 1

    # Build CLI overrides
    cli_overrides: dict = {}
    if args.mock:
        cli_overrides["mock_mode"] = True
    elif args.no_mock:
        cli_overrides["mock_mode"] = False

    # Load config
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path=config_path, cli_overrides=cli_overrides)

    # Validate
    issues = config.validate()
    for issue in issues:
        print_warning(issue)

    if not config.mock_mode and not config.openai_api_key:
        print_error(
            "Cannot run in live mode without an API key.\n"
            "  Either set OPENAI_API_KEY in .env or use --mock."
        )
        return 1

    # Run pipeline
    try:
        pipeline = Pipeline(config)
        pipeline.run(book_path, stage_range=args.stage)
    except Exception as exc:
        print_error(f"Pipeline failed: {exc}")
        logging.getLogger("fictioncast").debug("Traceback:", exc_info=True)
        return 1

    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Handle the ``info`` command."""
    from fictioncast.utils.file_io import load_project, read_json

    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = PROJECT_ROOT / project_dir
    project_dir = project_dir.resolve()

    try:
        manifest = load_project(project_dir)
    except FileNotFoundError as exc:
        print_error(str(exc))
        return 1

    console.print()
    console.rule("[bold bright_cyan] Project Info ", style="bright_cyan", characters="━")
    console.print()

    print_info(f"Title:     [bold]{manifest.get('book_title', 'Unknown')}[/bold]")
    print_info(f"Author:    {manifest.get('book_author', 'Unknown')}")
    print_info(f"Format:    {manifest.get('source_format', 'Unknown').upper()}")
    print_info(f"Created:   {manifest.get('created_at', 'Unknown')}")
    print_info(f"Updated:   {manifest.get('updated_at', 'Unknown')}")

    completed = manifest.get("stages_completed", [])
    total_scenes = manifest.get("total_scenes", 0)
    total_cost = manifest.get("total_cost_usd", 0.0)

    console.print()
    print_info("Pipeline Progress:")
    for stage_num, stage_name in STAGE_NAMES.items():
        if stage_num in completed:
            print_success(f"  Stage {stage_num}: {stage_name}")
        else:
            console.print(f"  [dim]  ○  Stage {stage_num}: {stage_name}[/dim]")

    if total_scenes:
        console.print()
        print_info(f"Total scenes: [bold]{total_scenes}[/bold]")

    if total_cost > 0:
        print_cost("Total spent", total_cost)

    console.print()
    print_info(f"Project path: [dim]{project_dir}[/dim]")
    console.print()

    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    """Handle the ``list`` command."""
    config = load_config()
    projects_dir = config.projects_dir

    if not projects_dir.exists():
        print_info("No projects found. Run the pipeline on a book to get started!")
        return 0

    project_dirs = sorted(
        [d for d in projects_dir.iterdir() if d.is_dir() and (d / "project.json").exists()]
    )

    if not project_dirs:
        print_info("No projects found. Run the pipeline on a book to get started!")
        return 0

    console.print()
    console.rule("[bold bright_cyan] FictionCast Projects ", style="bright_cyan", characters="━")
    console.print()

    from rich.table import Table

    table = Table(show_header=True, header_style="bold bright_magenta", expand=False)
    table.add_column("#", style="dim", width=3)
    table.add_column("Title", style="bold")
    table.add_column("Format", justify="center")
    table.add_column("Stages", justify="center")
    table.add_column("Scenes", justify="right")
    table.add_column("Cost", justify="right")

    for idx, pdir in enumerate(project_dirs, 1):
        try:
            from fictioncast.utils.file_io import load_project
            manifest = load_project(pdir)
            title = manifest.get("book_title", pdir.name)
            fmt = manifest.get("source_format", "?").upper()
            stages = manifest.get("stages_completed", [])
            stages_str = ",".join(str(s) for s in stages) if stages else "—"
            scenes = manifest.get("total_scenes", 0)
            scenes_str = str(scenes) if scenes else "—"
            cost = manifest.get("total_cost_usd", 0.0)
            cost_str = f"${cost:.2f}" if cost > 0 else "—"
            table.add_row(str(idx), title, fmt, stages_str, scenes_str, cost_str)
        except Exception:
            table.add_row(str(idx), pdir.name, "?", "?", "?", "?")

    console.print(table)
    console.print()

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Set up logging
    log_level = logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    handlers = {
        "run": _cmd_run,
        "info": _cmd_info,
        "list": _cmd_list,
    }

    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    exit_code = handler(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
