"""Pipeline orchestrator for the FictionCast processing pipeline.

Coordinates the execution of all pipeline stages, manages project folders,
tracks costs, and supports resuming from previously completed stages.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from fictioncast.config import Config
from fictioncast.providers.image import create_image_provider
from fictioncast.providers.llm import create_llm_provider
from fictioncast.providers.tts import create_tts_provider
from fictioncast.stages.ingest import run_ingest
from fictioncast.stages.parse import run_parse
from fictioncast.stages.scene_split import run_scene_split
from fictioncast.stages.tts import run_tts
from fictioncast.stages.prompts import run_prompts
from fictioncast.stages.images import run_images
from fictioncast.stages.video import run_video_assembly
from fictioncast.utils.file_io import (
    create_project,
    load_project,
    mark_stage_complete,
    save_project,
    write_json,
)
from fictioncast.utils.logging import (
    console,
    create_progress,
    print_banner,
    print_cost,
    print_error,
    print_info,
    print_stage_header,
    print_success,
    print_warning,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage registry
# ---------------------------------------------------------------------------

STAGE_NAMES: dict[int, str] = {
    1: "Ebook Ingestion",
    2: "Text Cleaning & Structuring",
    3: "AI Scene Splitting",
    4: "TTS Audio Generation",
    5: "AI Image Prompt Generation",
    6: "Image Generation & Review",
    7: "Video Assembly",
}


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------


class Pipeline:
    """Orchestrates the FictionCast processing pipeline.

    Args:
        config: Resolved pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._total_cost: float = 0.0

    def run(
        self,
        book_path: Path,
        stage_range: tuple[int, int] | None = None,
    ) -> Path:
        """Execute the pipeline on a single book.

        Args:
            book_path: Absolute path to the source ebook.
            stage_range: Optional ``(start, end)`` inclusive stage range.
                         Defaults to ``(1, 7)`` for the full pipeline.

        Returns:
            Path to the project directory.

        Raises:
            FileNotFoundError: If *book_path* does not exist.
            RuntimeError: If a required earlier stage has not been completed.
        """
        book_path = Path(book_path).resolve()
        if not book_path.exists():
            raise FileNotFoundError(f"Ebook not found: {book_path}")

        start, end = stage_range or (1, 7)

        # -- Banner & mode announcement ------------------------------------
        print_banner()

        if self.config.mock_mode:
            print_warning(
                "Running in [bold yellow]MOCK MODE[/bold yellow] — "
                "AI responses are simulated. No API calls will be made."
            )
        else:
            print_info(
                "Running in [bold green]LIVE MODE[/bold green] — "
                "real API calls will be made. Costs will apply."
            )

        console.print()

        # -- Project setup --------------------------------------------------
        project_dir = create_project(book_path, self.config.projects_dir)
        manifest = load_project(project_dir)
        completed: list[int] = manifest.get("stages_completed", [])

        print_info(f"Book: [bold]{manifest['book_title']}[/bold]")
        print_info(f"Format: [bold]{manifest['source_format'].upper()}[/bold]")
        print_info(f"Project: [dim]{project_dir}[/dim]")
        if completed:
            print_info(f"Previously completed stages: {completed}")
        console.print()

        # -- Create providers -----------------------------------------------
        llm = create_llm_provider(
            provider=self.config.effective_llm_provider,
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
            max_retries=self.config.llm_max_retries,
            **({"api_key": self.config.openai_api_key} if self.config.openai_api_key else {}),
        )
        tts_provider = create_tts_provider(
            provider=self.config.effective_tts_provider,
            model=self.config.tts_model,
            voice=self.config.tts_voice,
            speed=self.config.tts_speed,
            output_format=self.config.tts_output_format,
            **({"api_key": self.config.openai_api_key} if self.config.openai_api_key else {}),
        )
        image_provider = create_image_provider(
            provider=self.config.effective_image_provider,
            model=self.config.image_model,
            **({"api_key": self.config.openai_api_key} if self.config.openai_api_key else {}),
        )

        # -- Execute stages -------------------------------------------------
        source_path = project_dir / "source" / book_path.name

        for stage_num in range(start, end + 1):
            stage_name = STAGE_NAMES.get(stage_num, f"Stage {stage_num}")

            # Skip already-completed stages
            if stage_num in completed:
                print_info(
                    f"Stage {stage_num} ({stage_name}) already completed — "
                    "[dim]skipping[/dim]"
                )
                continue

            # Check prerequisites
            if stage_num > 1 and (stage_num - 1) not in completed:
                # The previous stage must be done
                prev_name = STAGE_NAMES.get(stage_num - 1, f"Stage {stage_num - 1}")
                raise RuntimeError(
                    f"Cannot run Stage {stage_num} ({stage_name}): "
                    f"Stage {stage_num - 1} ({prev_name}) has not been completed. "
                    f"Run stages sequentially or resume from stage {stage_num - 1}."
                )

            print_stage_header(stage_num, stage_name)

            try:
                self._run_stage(stage_num, project_dir, source_path, llm, tts_provider, image_provider)
                mark_stage_complete(project_dir, stage_num)
                completed.append(stage_num)
                print_success(f"Stage {stage_num} ({stage_name}) complete!")
            except Exception as exc:
                print_error(f"Stage {stage_num} ({stage_name}) failed: {exc}")
                raise

        # -- Summary --------------------------------------------------------
        console.print()
        console.rule("[bold bright_green] Pipeline Complete ", style="bright_green", characters="━")
        console.print()

        # Update manifest first so we have the cumulative total
        manifest = load_project(project_dir)
        llm_cost = llm.get_cost()
        tts_cost = tts_provider.get_cost()
        image_cost = image_provider.get_cost()
        total_cost = llm_cost + tts_cost + image_cost
        self._total_cost = total_cost

        manifest["total_cost_usd"] = manifest.get("total_cost_usd", 0.0) + total_cost
        save_project(project_dir, manifest)

        cost_label = "Estimated cost (mock)" if self.config.mock_mode else "Actual cost"
        if llm_cost > 0:
            print_cost(f"LLM (scene & prompts)", llm_cost)
        if tts_cost > 0:
            print_cost(f"TTS (narration)", tts_cost)
        if image_cost > 0:
            print_cost(f"Images (generation)", image_cost)
        print_cost(f"[bold]{cost_label} total (this run)[/bold]", total_cost)
        print_cost(f"[bold]Project cumulative total[/bold]", manifest["total_cost_usd"])

        # Save cost summary
        self._save_cost_summary(project_dir, llm_cost, tts_cost, image_cost, total_cost)

        console.print()
        print_success(f"Project output: [bold]{project_dir}[/bold]")
        console.print()

        return project_dir

    # ------------------------------------------------------------------
    # Stage dispatch
    # ------------------------------------------------------------------

    def _run_stage(
        self,
        stage_num: int,
        project_dir: Path,
        source_path: Path,
        llm,
        tts_provider,
        image_provider,
    ) -> None:
        """Dispatch to the appropriate stage runner."""
        if stage_num == 1:
            run_ingest(project_dir, source_path)
        elif stage_num == 2:
            run_parse(project_dir)
        elif stage_num == 3:
            ambient_tracks = []
            if self.config.ambient_dir.exists():
                ambient_tracks = [f.name for f in self.config.ambient_dir.iterdir() if f.is_file() and f.suffix.lower() in (".mp3", ".wav")]

            run_scene_split(
                project_dir,
                llm=llm,
                granularity=self.config.scene_granularity,
                ambient_tracks=ambient_tracks,
            )
        elif stage_num == 4:
            run_tts(project_dir, tts_provider=tts_provider)
        elif stage_num == 5:
            run_prompts(
                project_dir, 
                llm=llm, 
                style_profile=self.config.image_style_profile,
                characters=self.config.characters,
                landmarks=self.config.landmarks,
                items=self.config.items,
                environment=self.config.environment,
            )
        elif stage_num == 6:
            run_images(project_dir, image_provider=image_provider)
        elif stage_num == 7:
            run_video_assembly(project_dir, config=self.config)
        else:
            raise ValueError(
                f"Stage {stage_num} is not implemented. "
                "Valid stages: 1-7."
            )

    # ------------------------------------------------------------------
    # Cost tracking
    # ------------------------------------------------------------------

    def _save_cost_summary(
        self,
        project_dir: Path,
        llm_cost: float,
        tts_cost: float,
        image_cost: float,
        total_cost: float,
    ) -> None:
        """Write a cost summary JSON to the project's logs/ directory."""
        logs_dir = project_dir / "logs"
        logs_dir.mkdir(exist_ok=True)

        summary_path = logs_dir / "cost_summary.json"

        # Accumulate if a previous summary exists
        existing: dict = {}
        if summary_path.exists():
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except (json.JSONDecodeError, OSError):
                existing = {}

        runs: list[dict] = existing.get("runs", [])
        runs.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mock_mode": self.config.mock_mode,
            "llm_cost_usd": round(llm_cost, 4),
            "tts_cost_usd": round(tts_cost, 4),
            "image_cost_usd": round(image_cost, 4),
            "total_cost_usd": round(total_cost, 4),
        })

        cumulative = sum(r["total_cost_usd"] for r in runs)

        summary = {
            "cumulative_cost_usd": round(cumulative, 4),
            "total_runs": len(runs),
            "runs": runs,
        }
        write_json(summary_path, summary)

    @property
    def total_cost(self) -> float:
        """Total cost of the last pipeline run."""
        return self._total_cost
