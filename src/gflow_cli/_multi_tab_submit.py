"""Multi-tab submission wrapper for Flow's migrated composer.

Lives outside ``api/transports/migrated_composer.py`` so upstream's golden-master
contract (``tests/api/transports/test_migrated_composer_contract.py``) and
``api/transports/`` stay 100% untouched for clean upstream rebases.

Responsibilities:
* Parallel tab navigation (``ensure_editor_for``) outside the submit slot.
* Serialized ~2s DOM setup + submit click inside ``acquire_submit_slot``, with
  immediate release right after clicking Submit so all tabs wait in parallel.
* Safe per-tab attribution when ``allow_grid_recovery=False``:
  - ``ogiZ0b`` ``body_lost`` refuses ``_recover_images`` project-grid diffing.
  - ``Z9cAtf``/``iFxMud`` ``_StatusWire`` sets ``baseline_read=False`` so only
    explicit submit-reply IDs are accepted (never blind grid-diff fallback).
"""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import structlog

from gflow_cli.api.transports._mc_common import (
    IMAGE_ASPECT_LIGATURE,
    IMAGE_REPLY_BUDGET_S,
    IMAGE_STATUS_RPC,
    IMAGE_SUBMIT_RPC,
    SUBMIT_BUTTON,
    _guard_image_submit,
    _image_body_problem,
    _image_body_references,
    _outcome_unknown,
    request_body,
    url_rpcids,
)
from gflow_cli.api.transports._mc_submit_observe import (
    _aborted_before_send,
    _accepted,
    _closed_or_composer_error,
    _image_ids,
    _image_request_listener,
    _is_image_submit,
    _listen,
    _raise_if_ended,
    _StatusWire,
    _unconfirmed,
    _VerdictTracker,
    _wait_for_outcome,
    ogiz0b_reply_images,
)
from gflow_cli.api.transports.migrated_composer import (
    MigratedComposer,
    SubmitWatch,
    _unported_image_form,
    extract_project_id,
    is_direct_command_surface,
    overruled_by_stray_submit,
)
from gflow_cli.errors import (
    ConfigurationError,
    FlowHostMigratedError,
    ReferenceNotFoundError,
    TransportTimeoutError,
    WireFormatError,
    nothing_submitted,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from playwright.async_api import Locator, Page

    from gflow_cli.api.dto import GeneratedImage
    from gflow_cli.api.image import GenerateImageRequest

log = structlog.get_logger(__name__)


def _lost_body_multi_tab_error() -> TransportTimeoutError:
    return _outcome_unknown(
        f"migrated host: the {IMAGE_SUBMIT_RPC} submit reply body was lost during a "
        "multi-tab run; refusing project-grid diff fallback to prevent cross-tab "
        "image misattribution"
    )


class _MultiTabComposer(MigratedComposer):
    """MigratedComposer subclass adding post-click release and grid-recovery guard."""

    def __init__(self, *, on_submitted: Callable[[], None] | None = None) -> None:
        super().__init__()
        self._on_submitted = on_submitted

    async def _click(
        self,
        page: Page,
        locator: Locator,
        *,
        named: str,
        timeout: int = 5000,
    ) -> None:
        await super()._click(page, locator, named=named, timeout=timeout)
        if named == SUBMIT_BUTTON and self._on_submitted is not None:
            callback, self._on_submitted = self._on_submitted, None
            callback()

    async def submit_images_no_grid_recovery(
        self,
        page: Page,
        request: GenerateImageRequest,
        *,
        reference_ids: tuple[str, ...] = (),
        entity_ids: tuple[str, ...] = (),
        before_click: Callable[[], None] | None = None,
    ) -> list[GeneratedImage]:
        """Submit Image mode and read ONLY this tab's own wire replies (no grid diff)."""
        submit = await self._pre_submit_gate(page)
        loop = asyncio.get_running_loop()
        result: asyncio.Future[list[GeneratedImage]] = loop.create_future()
        route_error: asyncio.Future[WireFormatError] = loop.create_future()
        body_lost: asyncio.Future[None] = loop.create_future()

        guarded = bool(reference_ids or entity_ids)
        verdicts = _VerdictTracker(guarded=guarded)
        submit_left = asyncio.Event()

        def problem_of(raw: Any) -> str | None:
            return _image_body_problem(request_body(raw), reference_ids, request.model, entity_ids)

        on_request = _image_request_listener(
            route_error, verdicts, guarded=guarded, problem_of=problem_of
        )

        async def on_response(response: Any) -> None:
            await _handle_ogiz0b_response(response, request, result, body_lost)

        async def guard(route: Any, raw_request: Any) -> None:
            await _guard_multi_tab_request(
                route,
                raw_request,
                reference_ids=reference_ids,
                entity_ids=entity_ids,
                request=request,
                verdicts=verdicts,
                submit_left=submit_left,
                route_error=route_error,
            )

        # baseline_read=False disables project-grid diff fallback on Z9cAtf/iFxMud;
        # only images whose ids came from THIS tab's own submit reply are accepted.
        status = _StatusWire(
            request,
            result,
            body_lost,
            verdicts,
            submit_left,
            known={*reference_ids, *entity_ids},
            attached=(*reference_ids, *entity_ids),
            baseline_read=False,
        )
        listeners = {
            "request": (on_request, status.on_request),
            "response": (on_response, status.on_response),
        }
        _listen(page.on, listeners)
        try:
            if guarded:
                await page.route(_is_image_submit, guard)
            await self._await_submit_enabled(
                page, submit, disabled="migrated host: image submit stayed disabled (host=migrated)"
            )
            async with _closed_or_composer_error(
                page, before_click, watch=request.count == 1
            ) as closed:
                await self._click(page, submit, named=SUBMIT_BUTTON, timeout=5000)
                await _wait_for_outcome(
                    {result, body_lost, closed}, route_error, submit_left, IMAGE_REPLY_BUDGET_S
                )
                status.settle_partial()
                await _raise_if_ended(
                    route_error,
                    verdicts,
                    submit_left,
                    closed,
                    (result,),
                    accepted=_accepted(result, _image_ids),
                    replied=(body_lost,),
                )
                if body_lost.done():
                    await verdicts.raise_unguarded()
                    raise _lost_body_multi_tab_error()
                if not result.done():
                    raise _outcome_unknown(
                        f"migrated host: no {IMAGE_SUBMIT_RPC} or {IMAGE_STATUS_RPC} image "
                        f"result within {IMAGE_REPLY_BUDGET_S:.0f}s of clicking submit"
                    )
                return result.result()
        finally:
            if result.done() and not result.cancelled():
                result.exception()
            _listen(page.remove_listener, listeners)
            if guarded:
                try:
                    await page.unroute(_is_image_submit, guard)
                except Exception as exc:  # noqa: BLE001 - must not mask the real outcome
                    log.debug("migrated.image_submit_unroute_failed", error=type(exc).__name__)


async def _handle_ogiz0b_response(
    response: Any,
    request: GenerateImageRequest,
    result: asyncio.Future[list[GeneratedImage]],
    body_lost: asyncio.Future[None],
) -> None:
    url = str(getattr(response, "url", ""))
    if IMAGE_SUBMIT_RPC not in url_rpcids(url) or result.done() or body_lost.done():
        return
    status = int(getattr(response, "status", 0) or 0)
    if status != 200:  # noqa: PLR2004
        result.set_exception(
            WireFormatError(
                detail=f"migrated image submit answered HTTP {status}",
                status=status,
                route=f"batchexecute:{IMAGE_SUBMIT_RPC}",
            )
        )
        return
    try:
        text = await response.text()
    except Exception:  # noqa: BLE001 - delivered through body_lost
        body_lost.set_result(None)
        return
    try:
        images = ogiz0b_reply_images(text, request)
    except Exception as exc:  # noqa: BLE001 - delivered through result future
        result.set_exception(exc)
        return
    result.set_result(images)


async def _guard_multi_tab_request(
    route: Any,
    raw_request: Any,
    *,
    reference_ids: tuple[str, ...],
    entity_ids: tuple[str, ...],
    request: GenerateImageRequest,
    verdicts: _VerdictTracker,
    submit_left: asyncio.Event,
    route_error: asyncio.Future[WireFormatError],
) -> None:
    def _judge(problem: str | None) -> None:
        verdicts.judged(raw_request, aborted=problem is not None)
        if problem is None:
            submit_left.set()
        elif not route_error.done():
            route_error.set_result(_aborted_before_send(problem, IMAGE_SUBMIT_RPC))

    try:
        problem = await _guard_image_submit(
            route,
            raw_request,
            reference_ids,
            request.model,
            entity_ids,
            on_judged=_judge,
        )
    except Exception:
        _unconfirmed(route_error)
        raise
    found = _image_body_references(request_body(raw_request))
    log.info(
        "migrated.image_submit_guarded",
        outcome="aborted" if problem else "passed",
        references=len(reference_ids),
        characters=len(entity_ids),
        body_media=None if found is None else len(found[0]),
        body_characters=None if found is None else len(found[1]),
    )


async def _compose_on_tab(
    composer: _MultiTabComposer,
    page: Page,
    pid: str,
    request: GenerateImageRequest,
    *,
    name_resolver: Callable[[str], str | None] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    reference_ids: tuple[str, ...] = ()
    if request.refs:
        reference_ids = await composer.reference_existing(
            page, pid, request, name_resolver=name_resolver
        )
    else:
        await composer.apply_image_settings(page, request)
    if request.ref_paths:
        reference_ids = await composer.attach_references(page, pid, request.ref_paths)
        chips = await composer.read_chips(page)
        if len(chips) != len(reference_ids):
            raise ReferenceNotFoundError(
                detail=(
                    f"migrated host: {len(reference_ids)} image reference(s) uploaded but "
                    f"{len(chips)} mention chip(s) were bound before submit"
                )
            )
    entity_ids: tuple[str, ...] = ()
    if request.reference_entity_names:
        entity_ids = await composer.attach_character_entities(
            page,
            entity_ids=tuple(request.reference_entities),
            names=tuple(request.reference_entity_names),
            clear=not reference_ids,
        )
    await composer.send_prompt(
        page, request.prompt, append=bool(reference_ids) or bool(entity_ids)
    )
    direct_command = await is_direct_command_surface(page)
    return reference_ids, tuple(e for e in entity_ids if e), direct_command


async def _run_agent_surface_with_slot(
    page: Page,
    request: GenerateImageRequest,
    pid: str,
    acquire_submit_slot: Callable[[], Awaitable[Callable[[bool], None]]] | None,
) -> list[GeneratedImage]:
    from gflow_cli.api.transports import agent_only_composer as agent  # noqa: PLC0415 - cycle

    release_slot = await acquire_submit_slot() if acquire_submit_slot is not None else None
    submitted = False
    try:
        res = await agent.run_agent_images(page, request, project_id=pid)
        submitted = True
        return res
    finally:
        if release_slot is not None:
            release_slot(submitted)


async def _submit_within_slot(
    composer: _MultiTabComposer,
    page: Page,
    pid: str,
    request: GenerateImageRequest,
    *,
    name_resolver: Callable[[str], str | None] | None,
    allow_grid_recovery: bool,
) -> list[GeneratedImage]:
    with SubmitWatch(page) as watch, nothing_submitted(sent=watch.seen):
        reference_ids, entity_ids, direct_command = await _compose_on_tab(
            composer, page, pid, request, name_resolver=name_resolver
        )
    with watch, overruled_by_stray_submit(watch.seen):
        before_click = lambda: watch.close_before_click(direct_command=direct_command)  # noqa: E731
        if allow_grid_recovery:
            return await composer.submit_images_and_observe(
                page,
                request,
                reference_ids=reference_ids,
                entity_ids=entity_ids,
                before_click=before_click,
            )
        return await composer.submit_images_no_grid_recovery(
            page,
            request,
            reference_ids=reference_ids,
            entity_ids=entity_ids,
            before_click=before_click,
        )


async def run_images_on_tab(
    page: Page,
    request: GenerateImageRequest,
    *,
    project_id: str | None,
    out_dir: Path | None = None,
    name_resolver: Callable[[str], str | None] | None = None,
    allow_grid_recovery: bool = False,
    acquire_submit_slot: Callable[[], Awaitable[Callable[[bool], None]]] | None = None,
) -> list[GeneratedImage]:
    """Run one migrated-composer image request on a pooled tab with pipelined submit."""
    from gflow_cli.api.transports import agent_only_composer as agent  # noqa: PLC0415 - cycle

    _ = out_dir
    unported = _unported_image_form(request)

    def refuse() -> FlowHostMigratedError:
        return FlowHostMigratedError(
            detail=(
                "Flow served flow.google.com, where gflow drives t2i "
                f"and i2i from local files; {unported} is not ported yet (#639)"
            )
        )

    needs_classic = (
        agent.unported_image(request) is not None or request.aspect not in IMAGE_ASPECT_LIGATURE
    )
    if unported is not None and needs_classic:
        raise refuse()
    pid = project_id or extract_project_id(page.url)
    if not pid:
        raise ConfigurationError(
            detail=(
                "image generation on flow.google.com needs an existing project; pass --project <id>"
            )
        )

    release_slot: Callable[[bool], None] | None = None
    submitted = False

    def _on_submitted() -> None:
        nonlocal submitted
        submitted = True
        if release_slot is not None:
            release_slot(True)

    composer = _MultiTabComposer(on_submitted=_on_submitted)
    with nothing_submitted():
        surface = await composer.ensure_editor_for(page, pid, needs_classic=needs_classic)
    if surface == "agent_only":
        return await _run_agent_surface_with_slot(page, request, pid, acquire_submit_slot)
    if unported is not None:
        raise refuse()

    release_slot = await acquire_submit_slot() if acquire_submit_slot is not None else None
    try:
        return await _submit_within_slot(
            composer,
            page,
            pid,
            request,
            name_resolver=name_resolver,
            allow_grid_recovery=allow_grid_recovery,
        )
    finally:
        if release_slot is not None:
            release_slot(submitted)
