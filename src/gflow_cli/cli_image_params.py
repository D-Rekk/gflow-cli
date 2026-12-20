"""Image-to-image request parameters for ``gflow image i2i``.

Extracted from :mod:`gflow_cli.cli_image` to keep that module under the size gate.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from rich.table import Table

from gflow_cli._cli_helpers import print_result_warnings, safe_path_text
from gflow_cli.api import routes
from gflow_cli.api.image import IMAGES_MISSING_HINT, GenerateImageRequest, ImageRef
from gflow_cli.errors import ConfigurationError
from gflow_cli.image_batch import (
    MAX_PROMPT_FILE_BYTES,
    BatchPromptItem,
    parse_prompt_lines,
    prompt_items_from_parsed,
    prompt_items_from_texts,
    read_prompt_file,
)
from gflow_cli.profile_store import account_locale_for

if TYPE_CHECKING:
    from rich.console import Console

    from gflow_cli.api.client import FlowApiClient
    from gflow_cli.api.dto import GeneratedImage
    from gflow_cli.api.image import (
        AgentInstruction,
        Aspect,
        ImageResolution,
        Model,
        ThinkingLevel,
    )
    from gflow_cli.config import UiMode
    from gflow_cli.tools.invocation import AppliedTool

I2I_PROJECT_TITLE = "gflow-cli i2i"


@dataclass(frozen=True)
class I2IParams:
    """Bundles image-generation options for :func:`_run_i2i`.

    Separating these from the profile/transport/output fields keeps the
    function signature below Sonar's 13-parameter limit (S107) while preserving
    every CLI option.
    """

    prompt: str
    classified_refs: list[ImageRef | Path]
    aspect: Aspect
    model: Model
    reference_entities: tuple[str, ...]
    reference_entity_names: tuple[str, ...]
    # Tool provenance (set when a --tool rewrote the prompt; recorded only).
    original_prompt: str | None = None
    tool: AppliedTool | None = None
    instructions: tuple[AgentInstruction, ...] | None = None
    ui_mode: UiMode | None = None
    thinking_level: ThinkingLevel | None = None
    resolution: ImageResolution | None = None


def i2i_request(params: I2IParams, uuid_refs: list[ImageRef]) -> GenerateImageRequest:
    return GenerateImageRequest(
        prompt=params.prompt,
        aspect=params.aspect,
        model=params.model,
        refs=tuple(uuid_refs),
        ref_paths=tuple(r for r in params.classified_refs if isinstance(r, Path)),
        reference_entities=params.reference_entities,
        reference_entity_names=params.reference_entity_names,
        original_prompt=params.original_prompt,
        tool=params.tool,
        instructions=params.instructions,
        ui_mode=params.ui_mode,
        thinking_level=params.thinking_level,
        resolution=params.resolution,
    )


def count_t2i_sources(
    prompts: tuple[str, ...],
    prompts_file: Path | None,
    read_stdin: bool,
) -> int:
    return int(bool(prompts)) + int(prompts_file is not None) + int(read_stdin)


def validate_t2i_input(
    prompts: tuple[str, ...],
    prompts_file: Path | None,
    read_stdin: bool,
) -> None:
    """Raise click.UsageError for invalid t2i flag combinations.

    Click's IntRange already bounds count to [1, 4]; this enforces that
    exactly one prompt source is used.
    """
    source_count = count_t2i_sources(prompts, prompts_file, read_stdin)
    if source_count == 0:
        msg = "Provide a prompt, multiple prompts, --prompts-file, or --stdin."
        raise click.UsageError(msg)
    if source_count > 1:
        msg = (
            "Prompt sources are mutually exclusive: use positional prompts, "
            "--prompts-file, or --stdin."
        )
        raise click.UsageError(
            msg,
        )


def build_t2i_batch_prompts(
    prompts: tuple[str, ...],
    prompts_file: Path | None,
    read_stdin: bool,
    aspect: str,
    model: str,
    count: int,
) -> tuple[BatchPromptItem, ...]:
    """Build batch prompt items from whichever input source was given."""
    try:
        if prompts_file is not None:
            parsed = read_prompt_file(prompts_file)
            return prompt_items_from_parsed(parsed, aspect_ratio=aspect, model=model, count=count)
        if read_stdin:
            raw_stdin = sys.stdin.read(MAX_PROMPT_FILE_BYTES + 1)
            if len(raw_stdin) > MAX_PROMPT_FILE_BYTES:
                msg = (
                    f"Standard input exceeds the maximum allowed size of "
                    f"{MAX_PROMPT_FILE_BYTES // 1024} KiB."
                )
                raise click.UsageError(msg)
            parsed = parse_prompt_lines(raw_stdin, source_label="--stdin")
            return prompt_items_from_parsed(parsed, aspect_ratio=aspect, model=model, count=count)
        return prompt_items_from_texts(
            prompts, aspect_ratio=aspect, model=model, count=count, source_label="positional"
        )
    except ConfigurationError as exc:
        raise click.UsageError(str(exc)) from exc


def print_undownloaded_hint(
    client: FlowApiClient, profile_name: str, project_id: str, media_ids: list[str]
) -> None:
    """Tell the user where the generated images still are (#1035). stderr only."""
    try:
        url = routes.project_editor_url_or_none(account_locale_for(profile_name), project_id)
        if url is not None and getattr(client.transport, "last_image_route", None) == "migrated":
            from gflow_cli.api.transports.migrated_composer import (  # noqa: PLC0415
                MIGRATED_PROJECT_URL,
            )

            url = MIGRATED_PROJECT_URL.format(project_id=project_id)
    except Exception:  # noqa: BLE001 - a hint must never replace the real error
        url = None
    click.echo(
        f"Flow generated {len(media_ids)} image(s), but the download failed. They are "
        "still in the Flow project, and `gflow data list images` keeps their ids.",
        err=True,
    )
    click.echo(f"  media id(s): {', '.join(media_ids)}", err=True)
    click.echo(f"  project: {url or project_id}", err=True)


def print_missing_images_note(
    console: Console, requested: int, returned: int, warnings: list[Any]
) -> None:
    """Lines under the table: fewer images than requested (#1489), result checks (#1534)."""
    if returned < requested:
        console.print(f"{returned} of {requested} images returned. {IMAGES_MISSING_HINT}")
    print_result_warnings(console, warnings)


def print_t2i_summary(
    console: Console, title: str, images: list[GeneratedImage], saved_paths: list[Path]
) -> None:
    """Render a Rich table of generated images and where they landed."""
    table = Table(title=title)
    table.add_column("media_name", overflow="fold")
    table.add_column("seed", justify="right")
    table.add_column("dimensions")
    table.add_column("output_path", overflow="fold")
    for img, path in zip(images, saved_paths, strict=False):
        w, h = img.dimensions
        table.add_row(img.media_name, str(img.seed), f"{w}x{h}", safe_path_text(path))
    console.print(table)
