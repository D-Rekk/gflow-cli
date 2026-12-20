"""Multi-tab image generation coordinator for Flow.

Multiplies Flow's native 4x image generation across N parallel tabs inside a single
persistent BrowserContext and Flow project:

* Batch fan-out: runs ``gflow run`` and multi-prompt ``gflow image t2i`` across N tabs
  with ``batch:N`` DAG dependency ordering and async-safe shared local ``--ref`` upload
  deduplication.
* Single-prompt count splitting: splits ``--count > 4`` (e.g. ``--count 16 --tabs 4`` ->
  ``4+4+4+4``, or ``10`` -> ``4+4+2``) into parallel 4x tab submits in one project.
* Pipelined submit + parallel wait/download: serializes only the ~2s DOM setup and
  submit click behind :class:`PipelinedSubmitGate` (with configurable stagger jitter),
  releasing immediately after the click so all tabs wait and download in parallel.
* Attribution safety: disables project-grid diff recovery (``allow_grid_recovery=False``)
  when ``tabs > 1`` so a lost ``ogiZ0b`` body never claims another tab's images.
* Account-safe error policy: single-prompt content-policy / input errors fail only that
  row (unless ``--fail-fast``); rate-limit (429), WAF / ``PUBLIC_ERROR_UNUSUAL_ACTIVITY``,
  auth expiry, and quota errors immediately stop dispatching queued prompts while letting
  already in-flight tabs finish cleanly so no generated images are lost.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import click
import structlog

from gflow_cli import json_output
from gflow_cli._cli_helpers import ensure_project, image_route
from gflow_cli._multi_tab_submit import run_images_on_tab
from gflow_cli.api.client import FlowApiClient, validate_image_file
from gflow_cli.api.dto import GeneratedImage, ProjectInfo
from gflow_cli.api.generation_route import Route
from gflow_cli.api.image import (
    PARTIAL_RESULT_EXIT_CODE,
    Aspect,
    GenerateImageRequest,
    ImageRef,
    ImageResolution,
    Model,
    partial_missing_ids,
    saved_images_warnings,
)
from gflow_cli.api.submit_policy import BrowserVisibility
from gflow_cli.api.transports import resolve_transport_name
from gflow_cli.api.transports.batchexecute import UNUSUAL_ACTIVITY_REASON
from gflow_cli.api.transports.migrated_composer import MigratedComposer
from gflow_cli.config import Settings, get_settings
from gflow_cli.data.models import OperationKind
from gflow_cli.data.recorder import (
    OperationRecorder,
    escalate_asset_collision,
    record_failed_operation_safe,
    record_undownloaded_images_safe,
)
from gflow_cli.errors import (
    AuthExpiredError,
    AuthMissingError,
    DataIntegrityError,
    DataStoreError,
    FlowAccessUnavailableError,
    FlowAccountChooserError,
    GFlowError,
    MediaAttributionError,
    ModelQuotaReachedError,
    RateLimitError,
    RpcResponseUnavailableError,
    WafRejectionError,
    exit_code_for,
    legacy_exit_code_for,
    nothing_submitted,
)
from gflow_cli.paths import image_output_path, numbered_path
from gflow_cli.storage import cloud_info_from_path

if TYPE_CHECKING:
    from collections.abc import Callable

    from playwright.async_api import Page

    from gflow_cli.image_batch import BatchOutcome, BatchPromptItem

logger = structlog.get_logger(__name__)

DEFAULT_MULTI_TABS: int = 3
MIN_TABS: int = 1
MAX_TABS: int = 8
MAX_NATIVE_COUNT: int = 4
MAX_SINGLE_PROMPT_SPLIT_COUNT: int = 64
DEFAULT_TAB_STAGGER_RANGE: tuple[float, float] = (1.5, 3.0)

#: Errors that immediately halt dispatching new queued prompts while allowing
#: already in-flight tabs to finish cleanly.
STOP_DISPATCH_ERROR_TYPES: tuple[type[GFlowError], ...] = (
    RateLimitError,
    WafRejectionError,
    AuthExpiredError,
    AuthMissingError,
    FlowAccountChooserError,
    FlowAccessUnavailableError,
    ModelQuotaReachedError,
)


class _DispatchStopped(Exception):  # noqa: N818 - internal control-flow signal
    """Raised when a queued worker wakes after another tab triggered stop-dispatch."""


def split_count_chunks(total: int, *, max_per_submit: int = MAX_NATIVE_COUNT) -> tuple[int, ...]:
    """Split ``total`` images into native-sized submit chunks (e.g. ``10 -> (4, 4, 2)``)."""
    if total < 1:
        msg = f"count must be >= 1, got {total}"
        raise ValueError(msg)
    if max_per_submit < 1:
        msg = f"max_per_submit must be >= 1, got {max_per_submit}"
        raise ValueError(msg)
    full, rem = divmod(total, max_per_submit)
    chunks = [max_per_submit] * full
    if rem:
        chunks.append(rem)
    return tuple(chunks)


def resolve_tabs(cli_tabs: int | None, settings: Settings | None = None) -> int:
    """Resolve effective tab count: explicit CLI ``--tabs`` > ``GFLOW_CLI_TABS`` > 1."""
    if cli_tabs is not None:
        return cli_tabs
    active = settings if settings is not None else get_settings()
    if active.tabs is not None:
        return active.tabs
    return 1


def resolve_tab_stagger_range(
    jitter_range: tuple[float, float] | None,
    *,
    explicit_jitter: bool = False,
    settings: Settings | None = None,
) -> tuple[float, float]:
    """Resolve inter-submit stagger jitter for multi-tab runs (default 1.5-3.0s)."""
    if explicit_jitter and jitter_range is not None:
        return jitter_range
    active = settings if settings is not None else get_settings()
    if active.jitter_range is not None:
        from gflow_cli.config import parse_jitter_range

        return parse_jitter_range(active.jitter_range)
    return DEFAULT_TAB_STAGGER_RANGE


def multi_tab_visibility(settings: Settings) -> BrowserVisibility:
    """Headless-first visibility for multi-tab runs; explicit ``headed`` or CDP overrides."""
    if settings.cdp_url or settings.browser_visibility == "headed":
        return BrowserVisibility.HEADED
    return BrowserVisibility.HEADLESS


def _uses_direct_transport(transport: str | None) -> bool:
    return resolve_transport_name(transport) == "direct_http"


def multi_tab_client_settings(
    base: Settings, *, tabs: int, transport: str | None = None
) -> Settings:
    """Build per-run Settings with pooled tab count and lean Chromium flags enabled.

    When ``direct_http`` is active, reserve one extra page so ``client._page`` (used by
    ``DirectHttpTransport``) is never navigated or ``about:blank``-parked by pooled UI tabs.
    """
    needed = tabs + 1 if tabs > 1 and _uses_direct_transport(transport) else tabs
    return base.model_copy(
        update={
            "concurrency": max(base.concurrency, needed),
            "lean_browser": True,
        }
    )


def is_stop_dispatch_error(exc: BaseException) -> bool:
    """Return True for account/rate/WAF/auth errors that must halt further dispatching."""
    if isinstance(exc, STOP_DISPATCH_ERROR_TYPES):
        return True
    if isinstance(exc, GFlowError):
        if exc.status in (401, 403, 429) or exc.next_action == "reauth":
            return True
        if UNUSUAL_ACTIVITY_REASON in (exc.detail or ""):
            return True
    return False


class PipelinedSubmitGate:
    """Serializes DOM setup + submit click with stagger jitter, then releases for parallel wait."""

    def __init__(
        self,
        *,
        stagger_range: tuple[float, float],
        stop_event: asyncio.Event,
    ) -> None:
        self._lock = asyncio.Lock()
        self._stagger_min, self._stagger_max = stagger_range
        self._stop_event = stop_event
        self._last_submit_at: float | None = None

    async def acquire(self) -> Callable[[bool], None]:
        """Acquire submit slot, wait remaining stagger, and return idempotent release callback."""
        if self._stop_event.is_set():
            raise _DispatchStopped
        await self._lock.acquire()
        released = False

        def _release(submitted: bool = False) -> None:
            nonlocal released
            if released:
                return
            released = True
            if submitted:
                self._last_submit_at = time.monotonic()
            self._lock.release()

        try:
            if self._stop_event.is_set():
                raise _DispatchStopped
            await self._wait_stagger()
            if self._stop_event.is_set():
                raise _DispatchStopped
        except BaseException:
            _release(False)
            raise
        return _release

    async def _wait_stagger(self) -> None:
        if self._last_submit_at is None or self._stagger_max <= 0:
            return
        target = random.uniform(self._stagger_min, self._stagger_max)  # noqa: S311 - pacing
        remaining = (self._last_submit_at + target) - time.monotonic()
        if remaining <= 0:
            return
        logger.info("multi_tab.stagger_sleep", seconds=round(remaining, 2))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), timeout=remaining)


def _file_dedup_key(path: Path) -> str:
    """Content-hash dedup key for a local reference file, falling back to resolved path."""
    resolved = path.resolve()
    try:
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    except OSError:
        return str(resolved)


class _SharedRefUploader:
    """Async-safe single-upload cache for shared local ``--ref`` files across tabs."""

    def __init__(self) -> None:
        self._uploads: dict[str, ImageRef] = {}
        self._lost: dict[str, RpcResponseUnavailableError] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def resolve(
        self,
        client: Any,
        project_id: str,
        ref_path: str,
        *,
        use_migrated_pool: bool,
        avoid_transport_page: bool = False,
    ) -> ImageRef:
        path = Path(ref_path)
        key = await asyncio.to_thread(_file_dedup_key, path)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._uploads:
                return self._uploads[key]
            if key in self._lost:
                raise self._lost[key]
            try:
                ref = await _upload_ref_once(
                    client,
                    project_id,
                    path,
                    use_migrated_pool=use_migrated_pool,
                    avoid_transport_page=avoid_transport_page,
                )
            except RpcResponseUnavailableError as exc:
                self._lost[key] = exc
                raise
            self._uploads[key] = ref
            return ref


async def _checkout_pooled_page(client: Any, *, avoid_transport_page: bool) -> Page:
    """Check out a pooled page, skipping ``client._page`` when ``direct_http`` owns it."""
    transport_page = getattr(client, "_page", None) if avoid_transport_page else None
    pages = getattr(client, "_pages", ())
    page: Page = await client._checkout_page()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    if transport_page is None or page is not transport_page or len(pages) <= 1:
        return page
    try:
        other: Page = await client._checkout_page()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    finally:
        client._checkin_page(page)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    return other


async def _upload_ref_once(
    client: Any,
    project_id: str,
    path: Path,
    *,
    use_migrated_pool: bool,
    avoid_transport_page: bool = False,
) -> ImageRef:
    """Upload ``path`` once, using a pooled page on UI-only runs to avoid page contention."""
    if not use_migrated_pool:
        return cast("ImageRef", await client.upload_reference(project_id, path))
    await validate_image_file(path)
    sha256 = await asyncio.to_thread(_file_dedup_key, path)
    page = await _checkout_pooled_page(client, avoid_transport_page=avoid_transport_page)
    try:
        composer = MigratedComposer()
        with nothing_submitted():
            surface = await composer.ensure_editor_for(page, project_id, needs_classic=True)
            if surface == "agent_only":
                from gflow_cli.api.transports import (  # noqa: PLC0415 - cycle
                    agent_only_composer as agent,
                )

                raise agent.refuse_unported("image-to-image")
            media_id, display_name = await composer.upload(page, project_id, path)
        return ImageRef(
            name=media_id,
            display_name=display_name,
            local_sha256=sha256,
            in_project=True,
        )
    finally:
        await _park_tab(page)
        client._checkin_page(page)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


async def _park_tab(page: Any) -> None:
    """Park a tab back on about:blank so the next prompt starts on a clean composer."""
    with contextlib.suppress(Exception):
        await page.goto("about:blank", wait_until="commit", timeout=5_000)


async def _download_image_compat(
    client: Any, img: GeneratedImage, target: Path, *, output_root: Path | None
) -> Path:
    """Call ``client.download_image`` passing ``output_root`` when the client supports it."""
    if output_root is not None:
        try:
            params = inspect.signature(client.download_image).parameters
            if "output_root" in params:
                return cast(
                    "Path", await client.download_image(img, target, output_root=output_root)
                )
        except (TypeError, ValueError):
            pass
    return cast("Path", await client.download_image(img, target))


def _uses_migrated_tab_pool(client: Any, transport: str | None, req: GenerateImageRequest) -> bool:
    """True when ``client`` has a real Playwright page pool and ``req`` runs via UI."""
    if getattr(client, "_context", None) is None or getattr(client, "_page_queue", None) is None:
        return False
    return image_route(req, transport=transport) is Route.UI


async def _generate_via_tab(
    *,
    client: Any,
    project_id: str,
    req: GenerateImageRequest,
    transport: str | None,
    out_dir: Path,
    gate: PipelinedSubmitGate,
    allow_grid_recovery: bool,
    name_resolver: Callable[[str], str | None] | None = None,
) -> list[GeneratedImage]:
    """Generate images for one request using either a pooled Playwright tab or client API."""
    if _uses_migrated_tab_pool(client, transport, req):
        page = await _checkout_pooled_page(
            client, avoid_transport_page=_uses_direct_transport(transport)
        )
        try:
            images = await run_images_on_tab(
                page,
                req,
                project_id=project_id,
                out_dir=out_dir,
                name_resolver=name_resolver,
                allow_grid_recovery=allow_grid_recovery,
                acquire_submit_slot=gate.acquire,
            )
            visibility = getattr(getattr(client, "visibility", None), "value", None)
            return [replace(img, visibility=visibility) for img in images]
        finally:
            await _park_tab(page)
            client._checkin_page(page)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    release = await gate.acquire()
    release(True)
    resolver_kw: dict[str, Any] = {} if name_resolver is None else {"name_resolver": name_resolver}
    if req.count == 1:
        img = await client.generate_image(project_id=project_id, req=req, **resolver_kw)
        return [img]
    return cast(
        "list[GeneratedImage]",
        await client.generate_images_batch(
            project_id=project_id, req=req, count=req.count, **resolver_kw
        ),
    )


def _build_batch_request(
    item: BatchPromptItem, reference: ImageRef | None
) -> GenerateImageRequest:
    resolution = ImageResolution.from_cli(item.resolution) if item.resolution else None
    return GenerateImageRequest(
        prompt=item.text,
        aspect=Aspect.from_cli(item.aspect_ratio),
        model=Model.from_cli(item.model),
        count=item.count,
        original_prompt=item.original_prompt,
        tool=item.tool,
        refs=(reference,) if reference is not None else (),
        resolution=resolution,
    )


def _error_fields(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, GFlowError):
        return {
            "error_type": exc.problem_type,
            "next_action": exc.next_action,
            "charged": exc.charged,
            "exit_code": legacy_exit_code_for(exc),
        }
    return {
        "error_type": type(exc).__name__,
        "next_action": None,
        "charged": None,
        "exit_code": 1,
    }


def _row_error_text(exc: GFlowError) -> str:
    error = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ModelQuotaReachedError) and exc.resets_at:
        error += f" (estimated reset: {exc.resets_at})"
    return error


def _empty_results() -> dict[int, BatchOutcome]:
    return {}


def _empty_str_set() -> set[str]:
    return set()


@dataclass
class _ParallelBatchContext:
    """Shared mutable state for one :func:`run_parallel_image_batch` run."""

    client: Any
    project_id: str
    project_title: str
    project_created: bool
    transport: str | None
    output_dir: Path
    continue_on_error: bool
    tabs: int
    gate: PipelinedSubmitGate
    stop_event: asyncio.Event
    uploader: _SharedRefUploader
    profile_name: str | None
    profile_dir: Path
    recorder: OperationRecorder | None
    command: str
    results: dict[int, BatchOutcome] = field(default_factory=_empty_results)
    seen_media_ids: set[str] = field(default_factory=_empty_str_set)
    stop_reason: str | None = None

    def trigger_stop(self, reason: str) -> None:
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()
            logger.warning("multi_tab.stop_dispatch", reason=reason)

    def claim_media_ids(
        self, item: BatchPromptItem, images: list[GeneratedImage], elapsed_ms: int
    ) -> BatchOutcome | None:
        """Fail loud if a parallel tab returned a media id already claimed by another row."""
        from gflow_cli.image_batch import BatchOutcome

        for img in images:
            if img.media_name and img.media_name in self.seen_media_ids:
                collision = MediaAttributionError(
                    detail=(
                        f"Parallel batch row {item.index} received duplicate media id "
                        f"{img.media_name!r} already attributed to another tab."
                    )
                )
                logger.warning(
                    "batch.media_attribution_collision", index=item.index, error=str(collision)
                )
                self.trigger_stop(type(collision).__name__)
                return BatchOutcome(
                    index=item.index,
                    prompt=item,
                    status="fail",
                    images=list(images),
                    error=f"{type(collision).__name__}: {collision}",
                    elapsed_ms=elapsed_ms,
                    **_error_fields(collision),
                )
        for img in images:
            if img.media_name:
                self.seen_media_ids.add(img.media_name)
        return None


async def _resolve_row_reference(
    ctx: _ParallelBatchContext, item: BatchPromptItem
) -> tuple[ImageRef | None, Path | None, BatchOutcome | None]:
    """Resolve ``batch:N`` or local ``ref`` for ``item``; returns early outcome on skip/fail."""
    from gflow_cli.image_batch import BatchOutcome, batch_parent

    parent = batch_parent(item)
    if parent is not None:
        parent_outcome = ctx.results.get(parent)
        if parent_outcome is None or not parent_outcome.images:
            skipped = parent_outcome is not None and parent_outcome.status == "skipped"
            return (
                None,
                None,
                BatchOutcome(
                    index=item.index,
                    prompt=item,
                    status="skipped",
                    error=f"parent row {parent} {'was skipped' if skipped else 'failed'}",
                ),
            )
        image = parent_outcome.images[0]
        ref_file = next(iter(parent_outcome.saved_paths), None)
        ref = ImageRef(
            name=image.media_name,
            display_name=image.display_name or "",
            in_project=True,
        )
        return ref, ref_file, None

    if item.ref is None:
        return None, None, None

    probe_req = _build_batch_request(item, None)
    use_pool = _uses_migrated_tab_pool(ctx.client, ctx.transport, probe_req)
    try:
        cached = await ctx.uploader.resolve(
            ctx.client,
            ctx.project_id,
            item.ref,
            use_migrated_pool=use_pool,
            avoid_transport_page=_uses_direct_transport(ctx.transport),
        )
    except Exception as exc:  # noqa: BLE001 - per-row upload failure
        if is_stop_dispatch_error(exc):
            ctx.trigger_stop(type(exc).__name__)
        elif not ctx.continue_on_error:
            ctx.trigger_stop("fail_fast")
        logger.warning(
            "batch.reference_upload_failed", index=item.index, error_class=type(exc).__name__
        )
        return (
            None,
            None,
            BatchOutcome(
                index=item.index,
                prompt=item,
                status="fail",
                error=f"reference upload failed: {type(exc).__name__}: {exc}",
                **_error_fields(exc),
            ),
        )
    return cached, Path(item.ref), None


async def _download_row_images(
    ctx: _ParallelBatchContext,
    item: BatchPromptItem,
    req: GenerateImageRequest,
    images: list[GeneratedImage],
    row_dir: Path,
    elapsed_ms: int,
) -> tuple[list[Path], BatchOutcome | None]:
    """Download all generated images for a row, returning a failure outcome if download fails."""
    from gflow_cli.image_batch import BatchOutcome

    row_dir.mkdir(parents=True, exist_ok=True)
    stem = item.output_filename or f"prompt_{item.index}"
    mode = OperationKind.I2I if req.refs else OperationKind.T2I
    saved: list[Path] = []
    try:
        for img_idx, img in enumerate(images):
            target = row_dir / f"{stem}_{img_idx}.png"
            saved.append(await ctx.client.download_image(img, target))
    except BaseException as exc:
        missing = partial_missing_ids(images, saved, exc)
        logger.warning("batch.download_failed", index=item.index, error_class=type(exc).__name__)
        started: list[str] = []
        if ctx.profile_name is not None:
            started = record_undownloaded_images_safe(
                ctx.recorder,
                logger=logger,
                profile_name=ctx.profile_name,
                profile_dir=ctx.profile_dir,
                project=ProjectInfo(project_id=ctx.project_id, title=ctx.project_title),
                project_created=ctx.project_created,
                request=req,
                images=images,
                saved_paths=saved,
                input_media_ids=[ref.name for ref in req.refs],
                operation_kind=mode.value,
            )
        if not isinstance(exc, Exception):
            raise
        if ctx.profile_name is not None:
            record_failed_operation_safe(
                ctx.recorder,
                logger=logger,
                profile_name=ctx.profile_name,
                profile_dir=ctx.profile_dir,
                command=ctx.command,
                mode=mode,
                exc=exc,
                request=req,
                flow_project_id=ctx.project_id,
                flow_media_ids=started,
            )
        err_meta = _error_fields(exc)
        err_meta["exit_code"] = (
            PARTIAL_RESULT_EXIT_CODE if missing is not None else err_meta["exit_code"]
        )
        missing_ids = (
            missing if missing is not None else [img.media_name for img in images[len(saved) :]]
        )
        return saved, BatchOutcome(
            index=item.index,
            prompt=item,
            status="fail",
            saved_paths=saved,
            images=list(images),
            error=f"download failed: {type(exc).__name__}: {exc}",
            elapsed_ms=elapsed_ms,
            partial=missing is not None,
            missing_media_ids=missing_ids,
            route=images[0].route if images else None,
            visibility=images[0].visibility if images else None,
            **err_meta,
        )
    return saved, None


def _record_row_catalog(
    ctx: _ParallelBatchContext,
    item: BatchPromptItem,
    req: GenerateImageRequest,
    images: list[GeneratedImage],
    saved: list[Path],
) -> BatchOutcome | None:
    """Record a completed row in the local SQLite catalog; returns failure outcome on collision."""
    from gflow_cli.image_batch import BatchOutcome

    if ctx.recorder is None or ctx.profile_name is None:
        return None
    mode = OperationKind.I2I if req.refs else OperationKind.T2I
    try:
        ctx.recorder.record_generated_images(
            profile_name=ctx.profile_name,
            profile_dir=ctx.profile_dir,
            project=ProjectInfo(project_id=ctx.project_id, title=ctx.project_title),
            request=req,
            images=images,
            saved_paths=saved,
            cloud_storage_infos=[cloud_info_from_path(path) for path in saved],
            input_media_ids=[ref.name for ref in req.refs],
            operation_kind=mode.value,
            project_created=ctx.project_created,
        )
    except DataStoreError as exc:
        if isinstance(exc, DataIntegrityError):
            try:
                escalate_asset_collision(exc, images=images, saved_paths=saved)
            except MediaAttributionError as collision:
                logger.warning(
                    "batch.media_attribution_collision", index=item.index, error=str(collision)
                )
                return BatchOutcome(
                    index=item.index,
                    prompt=item,
                    status="fail",
                    saved_paths=saved,
                    images=list(images),
                    error=f"{type(collision).__name__}: {collision}",
                    **_error_fields(collision),
                )
        logger.warning(
            "data.persistence_failed_after_success",
            error_class=type(exc).__name__,
            flow_media_id=images[0].media_name if images else None,
            local_path=str(saved[0]) if saved else None,
        )
    return None


def _handle_row_generation_error(
    ctx: _ParallelBatchContext,
    item: BatchPromptItem,
    req: GenerateImageRequest,
    mode: OperationKind,
    exc: Exception,
    elapsed_ms: int,
) -> BatchOutcome:
    from gflow_cli.image_batch import BatchOutcome

    if ctx.profile_name is not None:
        record_failed_operation_safe(
            ctx.recorder,
            logger=logger,
            profile_name=ctx.profile_name,
            profile_dir=ctx.profile_dir,
            command=ctx.command,
            mode=mode,
            exc=exc,
            request=req,
            flow_project_id=ctx.project_id,
        )
    if is_stop_dispatch_error(exc):
        ctx.trigger_stop(type(exc).__name__)
    elif not ctx.continue_on_error:
        ctx.trigger_stop("fail_fast")
    if not isinstance(exc, GFlowError):
        raise exc
    return BatchOutcome(
        index=item.index,
        prompt=item,
        status="fail",
        error=_row_error_text(exc),
        elapsed_ms=elapsed_ms,
        visibility=getattr(getattr(ctx.client, "visibility", None), "value", None),
        **_error_fields(exc),
    )


async def _run_batch_item(ctx: _ParallelBatchContext, item: BatchPromptItem) -> BatchOutcome:
    """Execute one prompt row on a tab and return its :class:`BatchOutcome`."""
    from gflow_cli.image_batch import BatchOutcome

    if ctx.stop_event.is_set():
        return BatchOutcome(
            index=item.index,
            prompt=item,
            status="skipped",
            error=f"stopped dispatching after {ctx.stop_reason}" if ctx.stop_reason else None,
        )

    reference, reference_file, early = await _resolve_row_reference(ctx, item)
    if early is not None:
        return early

    req = _build_batch_request(item, reference)
    mode = OperationKind.I2I if req.refs else OperationKind.T2I
    row_dir = Path(item.output_dir) if item.output_dir else ctx.output_dir
    started_at = time.monotonic()

    try:
        images = await _generate_via_tab(
            client=ctx.client,
            project_id=ctx.project_id,
            req=req,
            transport=ctx.transport,
            out_dir=row_dir,
            gate=ctx.gate,
            allow_grid_recovery=ctx.tabs <= 1,
        )
    except _DispatchStopped:
        return BatchOutcome(
            index=item.index,
            prompt=item,
            status="skipped",
            error=f"stopped dispatching after {ctx.stop_reason}" if ctx.stop_reason else None,
        )
    except Exception as exc:
        elapsed_ms = round((time.monotonic() - started_at) * 1000)
        return _handle_row_generation_error(ctx, item, req, mode, exc, elapsed_ms)

    elapsed_ms = round((time.monotonic() - started_at) * 1000)
    dup_failure = ctx.claim_media_ids(item, images, elapsed_ms)
    if dup_failure is not None:
        return dup_failure
    saved, dl_failure = await _download_row_images(ctx, item, req, images, row_dir, elapsed_ms)
    if dl_failure is not None:
        if not ctx.continue_on_error:
            ctx.trigger_stop("fail_fast")
        return dl_failure

    collision = _record_row_catalog(ctx, item, req, images, saved)
    if collision is not None:
        return collision

    first_vis = images[0].visibility if images and images[0].visibility else None
    client_vis = getattr(getattr(ctx.client, "visibility", None), "value", None)
    return BatchOutcome(
        index=item.index,
        prompt=item,
        status="ok",
        saved_paths=saved,
        images=list(images),
        warnings=saved_images_warnings(
            req, images, saved, [reference_file] if reference_file else []
        ),
        elapsed_ms=elapsed_ms,
        route=images[0].route if images else None,
        visibility=first_vis or client_vis,
    )


def _prune_blocked_children(
    ctx: _ParallelBatchContext,
    pending: list[BatchPromptItem],
    parents: dict[int, int | None],
) -> None:
    """Resolve queued ``batch:N`` children whose parent already finished with no images."""
    from gflow_cli.image_batch import BatchOutcome

    changed = True
    while changed:
        changed = False
        for item in list(pending):
            parent = parents[item.index]
            if parent is None or parent not in ctx.results:
                continue
            parent_outcome = ctx.results[parent]
            if not parent_outcome.images:
                skipped = parent_outcome.status == "skipped"
                ctx.results[item.index] = BatchOutcome(
                    index=item.index,
                    prompt=item,
                    status="skipped",
                    error=f"parent row {parent} {'was skipped' if skipped else 'failed'}",
                )
                pending.remove(item)
                changed = True


def _partition_resumed_rows(
    ctx: _ParallelBatchContext,
    ordered: list[BatchPromptItem],
    resumed: dict[int, BatchOutcome] | None,
) -> list[BatchPromptItem]:
    pending: list[BatchPromptItem] = []
    for item in ordered:
        if resumed and (done := resumed.get(item.index)) is not None:
            ctx.results[item.index] = done
        else:
            pending.append(item)
    return pending


def _first_task_exception(done: set[asyncio.Task[None]]) -> BaseException | None:
    for task in done:
        exc = task.exception()
        if exc is not None:
            return exc
    return None


def _mark_pending_stopped(ctx: _ParallelBatchContext, pending: list[BatchPromptItem]) -> None:
    from gflow_cli.image_batch import BatchOutcome

    error_msg = f"stopped dispatching after {ctx.stop_reason}" if ctx.stop_reason else None
    for remaining in pending:
        ctx.results[remaining.index] = BatchOutcome(
            index=remaining.index,
            prompt=remaining,
            status="skipped",
            error=error_msg,
        )


async def _schedule_parallel_dag(
    ctx: _ParallelBatchContext,
    ordered: list[BatchPromptItem],
    resumed: dict[int, BatchOutcome] | None,
) -> list[BatchOutcome]:
    """Drive the dependency-aware multi-tab worker pool until all rows settle."""
    from gflow_cli.image_batch import batch_parent

    parents = {item.index: batch_parent(item) for item in ordered}
    pending = _partition_resumed_rows(ctx, ordered, resumed)
    in_flight: set[asyncio.Task[None]] = set()

    async def _worker(row: BatchPromptItem) -> None:
        ctx.results[row.index] = await _run_batch_item(ctx, row)

    def _spawn_ready() -> None:
        _prune_blocked_children(ctx, pending, parents)
        while len(in_flight) < ctx.tabs and not ctx.stop_event.is_set():
            ready = next(
                (r for r in pending if parents[r.index] is None or parents[r.index] in ctx.results),
                None,
            )
            if ready is None:
                break
            pending.remove(ready)
            in_flight.add(asyncio.create_task(_worker(ready)))

    _spawn_ready()
    while in_flight:
        done, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
        if (exc := _first_task_exception(done)) is not None:
            ctx.trigger_stop(type(exc).__name__)
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
            raise exc
        if not ctx.stop_event.is_set():
            _spawn_ready()

    _mark_pending_stopped(ctx, pending)
    return sorted(ctx.results.values(), key=lambda outcome: outcome.index)


async def run_parallel_image_batch(
    *,
    profile_dir: Path,
    transport: str | None,
    prompts: tuple[BatchPromptItem, ...],
    output_dir: Path,
    continue_on_error: bool,
    project_title: str,
    tabs: int = DEFAULT_MULTI_TABS,
    client_factory: Callable[..., Any] | None = None,
    jitter_range: tuple[float, float] | None = None,
    explicit_jitter: bool = False,
    _profile_name: str | None = None,
    _recorder: OperationRecorder | None = None,
    _command: str = "run",
    project_id: str | None = None,
    resumed: dict[int, BatchOutcome] | None = None,
    warning_sink: list[dict[str, str]] | None = None,
    resolved_project_sink: list[str] | None = None,
) -> list[BatchOutcome]:
    """Run ``prompts`` across ``tabs`` parallel tabs inside one FlowApiClient session."""
    from gflow_cli.image_batch import order_batch_rows, saved_title

    ordered = order_batch_rows(list(prompts))
    effective_tabs = max(MIN_TABS, min(tabs, MAX_TABS, max(1, len(ordered))))
    settings = get_settings()
    stagger = resolve_tab_stagger_range(
        jitter_range, explicit_jitter=explicit_jitter, settings=settings
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sink = warning_sink if warning_sink is not None else []
    project_created = project_id is None
    factory = client_factory or FlowApiClient

    client_kwargs: dict[str, Any] = {
        "profile_dir": profile_dir,
        "visibility": multi_tab_visibility(settings),
        "transport": transport,
    }
    if factory is FlowApiClient:
        client_kwargs["settings"] = multi_tab_client_settings(
            settings, tabs=effective_tabs, transport=transport
        )

    async with factory(**client_kwargs) as client:
        run_project_id, title_warnings = await ensure_project(client, project_id, project_title)
        sink.extend(title_warnings)
        if resolved_project_sink is not None:
            resolved_project_sink.append(run_project_id)
        stop_event = asyncio.Event()
        gate = PipelinedSubmitGate(stagger_range=stagger, stop_event=stop_event)
        ctx = _ParallelBatchContext(
            client=client,
            project_id=run_project_id,
            project_title=saved_title(sink, run_project_id, project_title),
            project_created=project_created,
            transport=transport,
            output_dir=output_dir,
            continue_on_error=continue_on_error,
            tabs=effective_tabs,
            gate=gate,
            stop_event=stop_event,
            uploader=_SharedRefUploader(),
            profile_name=_profile_name,
            profile_dir=profile_dir,
            recorder=_recorder,
            command=_command,
        )
        return await _schedule_parallel_dag(ctx, ordered, resumed)


def _chunk_output_target(
    *,
    img: GeneratedImage,
    slot_index: int,
    total_count: int,
    out: Path | None,
    output_root: Path,
    output_file: Path | None,
) -> Path:
    if output_file is not None:
        return output_file if total_count == 1 else numbered_path(output_file, slot_index)
    if out is not None:
        return out / f"{img.media_name}_{slot_index}.png"
    return image_output_path(output_root, job_id=img.media_name, index=slot_index)


def _empty_chunk_results() -> dict[
    int, tuple[list[GeneratedImage], list[Path], list[GeneratedImage]]
]:
    return {}


def _empty_attribution_errors() -> list[MediaAttributionError]:
    return []


def _empty_errors() -> list[Exception]:
    return []


@dataclass
class _SinglePromptSplitState:
    client: Any
    project: ProjectInfo
    req: GenerateImageRequest
    total_count: int
    effective_tabs: int
    out: Path | None
    output_root: Path
    output_file: Path | None
    transport: str | None
    name_resolver: Callable[[str], str | None] | None
    gate: PipelinedSubmitGate
    stop_event: asyncio.Event
    sem: asyncio.Semaphore
    chunk_results: dict[int, tuple[list[GeneratedImage], list[Path], list[GeneratedImage]]] = field(
        default_factory=_empty_chunk_results
    )
    seen_ids: set[str] = field(default_factory=_empty_str_set)
    attribution_errors: list[MediaAttributionError] = field(
        default_factory=_empty_attribution_errors
    )
    errors: list[Exception] = field(default_factory=_empty_errors)
    download_errors: list[Exception] = field(default_factory=_empty_errors)

    def _claim_unique_ids(self, imgs: list[GeneratedImage]) -> bool:
        for img in imgs:
            if img.media_name in self.seen_ids:
                self.attribution_errors.append(
                    MediaAttributionError(
                        detail=(
                            f"Multi-tab split received duplicate media id {img.media_name!r} "
                            "across parallel tabs; refusing misattributed output."
                        )
                    )
                )
                self.stop_event.set()
                return False
            self.seen_ids.add(img.media_name)
        return True

    async def _download_chunk(
        self, chunk_idx: int, imgs: list[GeneratedImage], start_slot: int
    ) -> None:
        saved_imgs: list[GeneratedImage] = []
        saved_paths: list[Path] = []
        confinement = self.output_root if self.out is None else None
        try:
            for offset, img in enumerate(imgs):
                target = _chunk_output_target(
                    img=img,
                    slot_index=start_slot + offset,
                    total_count=self.total_count,
                    out=self.out,
                    output_root=self.output_root,
                    output_file=self.output_file,
                )
                path = await _download_image_compat(
                    self.client, img, target, output_root=confinement
                )
                saved_imgs.append(img)
                saved_paths.append(path)
        except Exception as exc:  # noqa: BLE001 - isolate chunk download failure; preserve saved
            logger.warning(
                "multi_tab.chunk_download_failed",
                chunk=chunk_idx,
                saved=len(saved_paths),
                total=len(imgs),
                error_class=type(exc).__name__,
            )
            self.download_errors.append(exc)
            missing_imgs = imgs[len(saved_imgs) :]
            self.chunk_results[chunk_idx] = (saved_imgs, saved_paths, missing_imgs)
            return
        except BaseException:
            missing_imgs = imgs[len(saved_imgs) :]
            self.chunk_results[chunk_idx] = (saved_imgs, saved_paths, missing_imgs)
            raise
        self.chunk_results[chunk_idx] = (saved_imgs, saved_paths, [])

    async def run_chunk(self, chunk_idx: int, chunk_count: int, start_slot: int) -> None:
        async with self.sem:
            if self.stop_event.is_set():
                return
            out_dir = self.out if self.out is not None else self.output_root
            try:
                imgs = await _generate_via_tab(
                    client=self.client,
                    project_id=self.project.project_id,
                    req=replace(self.req, count=chunk_count),
                    transport=self.transport,
                    out_dir=out_dir,
                    gate=self.gate,
                    allow_grid_recovery=self.effective_tabs <= 1,
                    name_resolver=self.name_resolver,
                )
            except _DispatchStopped:
                return
            except GFlowError as exc:
                self.errors.append(exc)
                if is_stop_dispatch_error(exc):
                    self.stop_event.set()
                return
            if not self._claim_unique_ids(imgs):
                return
            await self._download_chunk(chunk_idx, imgs, start_slot)


def _chunk_start_slots(chunks: tuple[int, ...]) -> list[int]:
    slots: list[int] = []
    cursor = 1
    for chunk_count in chunks:
        slots.append(cursor)
        cursor += chunk_count
    return slots


async def _dedup_split_ref_paths(
    client: Any,
    project_id: str,
    req: GenerateImageRequest,
    *,
    transport: str | None,
) -> GenerateImageRequest:
    """Upload any remaining local ``ref_paths`` once before launching parallel split chunks."""
    if not req.ref_paths or not _uses_migrated_tab_pool(client, transport, req):
        return req
    uploader = _SharedRefUploader()
    avoid = _uses_direct_transport(transport)
    uploaded: list[ImageRef] = []
    for path in req.ref_paths:
        ref = await uploader.resolve(
            client,
            project_id,
            str(path),
            use_migrated_pool=True,
            avoid_transport_page=avoid,
        )
        uploaded.append(ref)
    return replace(req, refs=(*req.refs, *uploaded), ref_paths=())


async def run_single_prompt_multi_tab(
    *,
    client: Any,
    project: ProjectInfo,
    req: GenerateImageRequest,
    count: int,
    tabs: int,
    out: Path | None,
    output_root: Path,
    output_file: Path | None,
    transport: str | None,
    jitter_range: tuple[float, float] | None = None,
    explicit_jitter: bool = False,
    name_resolver: Callable[[str], str | None] | None = None,
) -> tuple[list[GeneratedImage], list[Path], Exception | None]:
    """Auto-split a single prompt with ``count > 4`` across ``tabs`` parallel 4x submits.

    Each tab waits and downloads its own images in parallel as soon as its submit
    completes. If a later chunk hits a stop-dispatch error (429/WAF/auth) or a
    mid-download failure, all already in-flight chunks finish and save their images so
    none are lost. Returned ``saved_paths`` is always a strict prefix of ``images`` so
    any undownloaded images trail at ``images[len(saved_paths):]``.
    """
    chunks = split_count_chunks(count)
    effective_tabs = max(MIN_TABS, min(tabs, MAX_TABS, len(chunks)))
    stagger = resolve_tab_stagger_range(
        jitter_range, explicit_jitter=explicit_jitter, settings=get_settings()
    )
    stop_event = asyncio.Event()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    effective_req = await _dedup_split_ref_paths(
        client, project.project_id, req, transport=transport
    )
    state = _SinglePromptSplitState(
        client=client,
        project=project,
        req=effective_req,
        total_count=count,
        effective_tabs=effective_tabs,
        out=out,
        output_root=output_root,
        output_file=output_file,
        transport=transport,
        name_resolver=name_resolver,
        gate=PipelinedSubmitGate(stagger_range=stagger, stop_event=stop_event),
        stop_event=stop_event,
        sem=asyncio.Semaphore(effective_tabs),
    )
    slots = _chunk_start_slots(chunks)
    tasks = [
        asyncio.create_task(state.run_chunk(idx, chunk_count, slots[idx]))
        for idx, chunk_count in enumerate(chunks)
    ]
    await asyncio.gather(*tasks)

    if state.attribution_errors:
        raise state.attribution_errors[0]

    saved_images: list[GeneratedImage] = []
    all_saved: list[Path] = []
    missing_images: list[GeneratedImage] = []
    for idx in range(len(chunks)):
        if idx in state.chunk_results:
            imgs_ok, paths_ok, imgs_miss = state.chunk_results[idx]
            saved_images.extend(imgs_ok)
            all_saved.extend(paths_ok)
            missing_images.extend(imgs_miss)

    all_images = [*saved_images, *missing_images]
    first_error: Exception | None = (
        state.download_errors[0]
        if state.download_errors
        else (state.errors[0] if state.errors else None)
    )
    if not all_images:
        if first_error is not None:
            raise first_error
        return [], [], None

    return all_images, all_saved, first_error


def split_partial_warning(exc: Exception) -> dict[str, Any]:
    """Structured result warning for a partial multi-tab split error."""
    detail = exc.detail if isinstance(exc, GFlowError) and exc.detail else str(exc)
    return {
        "type": "split_partial_error",
        "error_class": type(exc).__name__,
        "error_type": exc.problem_type if isinstance(exc, GFlowError) else type(exc).__name__,
        "next_action": exc.next_action if isinstance(exc, GFlowError) else None,
        "message": f"Multi-tab split stopped early after {type(exc).__name__}: {detail}",
    }


def apply_split_error_payload(payload: dict[str, Any], exc: Exception | None) -> dict[str, Any]:
    """Attach structured ``error`` metadata to a partial split JSON receipt."""
    if exc is None:
        return payload
    if isinstance(exc, GFlowError):
        return {**payload, "error": json_output.error_payload(exc)["error"]}
    return {**payload, "error": {"type": type(exc).__name__, "message": str(exc)}}


def exit_if_split_error(exc: Exception | None) -> None:
    """Exit non-zero after printing/recording a partial multi-tab split error."""
    if exc is None:
        return
    raise SystemExit(exit_code_for(exc) if isinstance(exc, GFlowError) else 1)


def handle_split_post_download(
    *,
    client: Any,
    recorder: OperationRecorder,
    profile_name: str,
    profile_dir: Path,
    project: ProjectInfo,
    project_created: bool,
    req: GenerateImageRequest,
    images: list[GeneratedImage],
    saved_paths: list[Path],
    split_err: Exception | None,
    operation_kind: str,
    undownloaded: list[str],
    input_media_ids: Any,
    split_errors: list[Exception] | None,
    print_hint: Callable[[Any, str, str, list[str]], None],
) -> None:
    """Apply single-tab partial/undownloaded accounting to a multi-tab split result."""
    if len(saved_paths) < len(images):
        missing = [img.media_name for img in images[len(saved_paths) :]]
        if saved_paths:
            print_hint(client, profile_name, project.project_id, missing)
            return
        undownloaded.extend(
            record_undownloaded_images_safe(
                recorder,
                logger=logger,
                profile_name=profile_name,
                profile_dir=profile_dir,
                project=project,
                project_created=project_created,
                request=req,
                images=images,
                saved_paths=saved_paths,
                input_media_ids=list(input_media_ids),
                operation_kind=operation_kind,
            )
        )
        print_hint(client, profile_name, project.project_id, undownloaded)
        if split_err is not None:
            raise split_err
        msg = "image download failed after generation"
        raise RuntimeError(msg)
    if split_err is not None and split_errors is not None:
        split_errors.append(split_err)


def batch_run_json_payload(
    *,
    outcomes: list[BatchOutcome],
    project_id: str | None,
    tabs: int,
    visibility: str | None,
) -> dict[str, Any]:
    """Serialize batch outcomes into a machine-readable JSON receipt for ``gflow run --json``."""
    rows: list[dict[str, Any]] = []
    for outcome in outcomes:
        images_payload = [
            {
                "media_name": img.media_name,
                "workflow_id": img.workflow_id,
                "local_path": str(path) if path is not None else None,
                "dimensions": {"width": img.dimensions[0], "height": img.dimensions[1]},
            }
            for img, path in _zip_images_and_paths(outcome.images, outcome.saved_paths)
        ]
        error_payload: dict[str, Any] | None = None
        if outcome.status == "fail" or (outcome.status == "skipped" and outcome.error):
            error_payload = {
                "type": outcome.error_type or "",
                "message": outcome.error or "",
                "next_action": outcome.next_action,
                "charged": outcome.charged,
            }
        rows.append(
            {
                "index": outcome.index,
                "status": outcome.status,
                "exit_code": outcome.exit_code,
                "requested": outcome.prompt.count,
                "route": outcome.route,
                "visibility": outcome.visibility or visibility,
                "elapsed_ms": outcome.elapsed_ms,
                "partial": outcome.partial,
                "missing_media_ids": list(outcome.missing_media_ids),
                "images": images_payload,
                "warnings": list(outcome.warnings),
                "error": error_payload,
            }
        )
    return {
        "command": "run",
        "project_id": project_id,
        "tabs": tabs,
        "visibility": visibility,
        "results": rows,
    }


def _zip_images_and_paths(
    images: list[GeneratedImage], saved_paths: list[Path]
) -> list[tuple[GeneratedImage, Path | None]]:
    out: list[tuple[GeneratedImage, Path | None]] = []
    for idx, img in enumerate(images):
        path = saved_paths[idx] if idx < len(saved_paths) else None
        out.append((img, path))
    return out


def tabs_option() -> Callable[[Any], Any]:
    """Decorator adding ``--tabs`` / ``-j`` (1-8) for multi-tab Flow generation."""
    return click.option(
        "-j",
        "--tabs",
        "tabs",
        default=None,
        type=click.IntRange(MIN_TABS, MAX_TABS),
        help=(
            f"Parallel browser tabs in the same Flow project ({MIN_TABS}-{MAX_TABS}; "
            f"recommended {DEFAULT_MULTI_TABS}). Overrides GFLOW_CLI_TABS. Enables "
            "headless-first Chrome (--headless=new) and --count > 4 splitting."
        ),
    )


def validate_image_count(
    *,
    count: int,
    effective_tabs: int,
    provider: str,
    is_multi_prompt: bool,
) -> None:
    """Validate ``-n`` / ``--count`` for ``t2i`` / ``i2i`` with multi-tab split support."""
    if provider.lower() == "gemini" and count > MAX_NATIVE_COUNT:
        raise click.BadParameter(
            f"{count} is not in the range 1<=x<={MAX_NATIVE_COUNT} for Gemini.",
            param_hint="'-n' / '--count'",
        )
    if is_multi_prompt and count > MAX_NATIVE_COUNT:
        raise click.BadParameter(
            f"{count} exceeds {MAX_NATIVE_COUNT} images per prompt row in multi-prompt mode.",
            param_hint="'-n' / '--count'",
        )
    if count > MAX_NATIVE_COUNT and effective_tabs <= 1:
        raise click.BadParameter(
            f"{count} exceeds {MAX_NATIVE_COUNT} images per tab. Pass --tabs N "
            f"(2-{MAX_TABS}, e.g. --tabs {DEFAULT_MULTI_TABS}) to split across parallel tabs.",
            param_hint="'-n' / '--count'",
        )


def single_prompt_client_kwargs(
    *,
    profile_dir: Path,
    default_visibility: BrowserVisibility,
    settings: Settings,
    transport: str | None,
    out_dir: Path,
    count: int,
    tabs: int,
) -> dict[str, Any]:
    """Build ``FlowApiClient`` kwargs for single-prompt ``t2i`` / ``i2i`` runs."""
    kwargs: dict[str, Any] = {
        "profile_dir": profile_dir,
        "visibility": default_visibility,
        "transport": transport,
        "out_dir": out_dir,
    }
    if tabs > 1:
        effective = min(tabs, len(split_count_chunks(count)))
        kwargs["visibility"] = multi_tab_visibility(settings)
        kwargs["settings"] = multi_tab_client_settings(
            settings, tabs=effective, transport=transport
        )
    return kwargs
