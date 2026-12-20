"""Tests for multi-tab image generation, pipelined submit, attribution safety, and CLI wiring."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from gflow_cli._multi_tab_submit import _MultiTabComposer
from gflow_cli.api.dto import GeneratedImage, ProjectInfo
from gflow_cli.api.image import Aspect, GenerateImageRequest, ImageRef, Model
from gflow_cli.api.submit_policy import BrowserVisibility
from gflow_cli.cli import main as cli
from gflow_cli.cli_run import BatchConfig
from gflow_cli.config import Settings
from gflow_cli.errors import (
    AuthExpiredError,
    ContentPolicyError,
    MediaAttributionError,
    NetworkError,
    RateLimitError,
    TransportTimeoutError,
    WafRejectionError,
    WireFormatError,
)
from gflow_cli.image_batch import BatchPromptItem
from gflow_cli.multi_tab import (
    DEFAULT_TAB_STAGGER_RANGE,
    PipelinedSubmitGate,
    _checkout_pooled_page,
    _DispatchStopped,
    batch_run_json_payload,
    is_stop_dispatch_error,
    multi_tab_client_settings,
    multi_tab_visibility,
    resolve_tab_stagger_range,
    resolve_tabs,
    run_parallel_image_batch,
    run_single_prompt_multi_tab,
    split_count_chunks,
)


def _img(media_id: str, prompt: str = "p") -> GeneratedImage:
    return GeneratedImage(
        media_name=media_id,
        workflow_id=f"wf-{media_id}",
        seed=1,
        prompt=prompt,
        model_name_type="nano3",
        aspect_ratio="1:1",
        fife_url=f"https://example.invalid/{media_id}.png",
        dimensions=(1024, 1024),
        visibility="headless",
    )


def test_split_count_chunks_boundaries() -> None:
    assert split_count_chunks(1) == (1,)
    assert split_count_chunks(4) == (4,)
    assert split_count_chunks(5) == (4, 1)
    assert split_count_chunks(10) == (4, 4, 2)
    assert split_count_chunks(16) == (4, 4, 4, 4)
    with pytest.raises(ValueError, match="count must be >= 1"):
        split_count_chunks(0)
    with pytest.raises(ValueError, match="max_per_submit must be >= 1"):
        split_count_chunks(4, max_per_submit=0)


def test_resolve_tabs_and_stagger_and_visibility() -> None:
    assert resolve_tabs(None, Settings()) == 1
    assert resolve_tabs(None, Settings(tabs=4)) == 4
    assert resolve_tabs(2, Settings(tabs=4)) == 2

    assert resolve_tab_stagger_range(None, settings=Settings()) == DEFAULT_TAB_STAGGER_RANGE
    assert (
        resolve_tab_stagger_range((5.0, 10.0), explicit_jitter=False, settings=Settings())
        == DEFAULT_TAB_STAGGER_RANGE
    )
    assert resolve_tab_stagger_range(
        (0.2, 0.4), explicit_jitter=True, settings=Settings(jitter_range="1-2")
    ) == (0.2, 0.4)
    assert resolve_tab_stagger_range(
        None, explicit_jitter=False, settings=Settings(jitter_range="0.5-1.0")
    ) == (0.5, 1.0)

    assert multi_tab_visibility(Settings()) is BrowserVisibility.HEADLESS
    assert multi_tab_visibility(Settings(browser_visibility="auto")) is BrowserVisibility.HEADLESS
    assert multi_tab_visibility(Settings(browser_visibility="headed")) is BrowserVisibility.HEADED


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (RateLimitError(detail="slow down", status=429), True),
        (WafRejectionError(detail="PUBLIC_ERROR_UNUSUAL_ACTIVITY"), True),
        (AuthExpiredError(detail="expired"), True),
        (WireFormatError(detail="HTTP 401", status=401), True),
        (WireFormatError(detail="HTTP 403", status=403), True),
        (WireFormatError(detail="HTTP 429", status=429), True),
        (WireFormatError(detail="HTTP 500", status=500), False),
        (ContentPolicyError(detail="unsafe"), False),
    ],
)
def test_is_stop_dispatch_error(exc: Exception, expected: bool) -> None:
    assert is_stop_dispatch_error(exc) is expected


@pytest.mark.asyncio
async def test_pipelined_submit_gate_serializes_click_and_overlaps_wait() -> None:
    stop_event = asyncio.Event()
    gate = PipelinedSubmitGate(stagger_range=(0.05, 0.05), stop_event=stop_event)
    submit_times: list[float] = []
    in_wait = 0
    max_in_wait = 0

    async def worker() -> None:
        nonlocal in_wait, max_in_wait
        release = await gate.acquire()
        submit_times.append(time.monotonic())
        release(True)
        in_wait += 1
        max_in_wait = max(max_in_wait, in_wait)
        await asyncio.sleep(0.15)
        in_wait -= 1

    await asyncio.gather(worker(), worker(), worker())
    assert len(submit_times) == 3
    assert submit_times[1] - submit_times[0] >= 0.04
    assert submit_times[2] - submit_times[1] >= 0.04
    assert max_in_wait >= 2


@pytest.mark.asyncio
async def test_pipelined_submit_gate_wakes_immediately_on_stop_event() -> None:
    stop_event = asyncio.Event()
    gate = PipelinedSubmitGate(stagger_range=(10.0, 10.0), stop_event=stop_event)

    release = await gate.acquire()
    release(True)

    async def trigger_stop() -> None:
        await asyncio.sleep(0.05)
        stop_event.set()

    started = time.monotonic()
    stopper = asyncio.create_task(trigger_stop())
    with pytest.raises(_DispatchStopped):
        await gate.acquire()
    await stopper
    assert time.monotonic() - started < 1.0


@pytest.mark.asyncio
async def test_submit_no_grid_recovery_releases_after_click_and_refuses_body_lost() -> None:
    events: list[str] = []
    listeners: dict[str, list[Any]] = {"request": [], "response": []}

    class _FakePage:
        url = "https://flow.google.com/fx/project/proj-1"

        def on(self, event: str, handler: Any) -> None:
            listeners.setdefault(event, []).append(handler)

        def remove_listener(self, event: str, handler: Any) -> None:
            if handler in listeners.get(event, []):
                listeners[event].remove(handler)

    class _LostBodyResponse:
        url = "https://flow.google.com/_/FlowAppUi/data/batchexecute?rpcids=ogiZ0b"
        status = 200

        async def text(self) -> str:
            raise RuntimeError("protocol error: no resource with given identifier")

    composer = _MultiTabComposer(on_submitted=lambda: events.append("on_submitted"))
    fake_page = _FakePage()
    fake_submit = MagicMock()

    async def fake_click(
        _self: Any, _page: Any, _loc: Any, *, named: str, timeout: int = 5000
    ) -> None:
        _ = (named, timeout)
        events.append("clicked")
        # Fire lost-body response AFTER click completes (simulating async response arrival)
        asyncio.get_running_loop().call_later(
            0.02,
            lambda: [
                asyncio.create_task(h(_LostBodyResponse())) for h in list(listeners["response"])
            ],
        )

    req = GenerateImageRequest(prompt="test", aspect=Aspect.SQUARE, model=Model.from_cli("nano3"))
    with (
        patch.object(_MultiTabComposer, "_pre_submit_gate", AsyncMock(return_value=fake_submit)),
        patch.object(_MultiTabComposer, "_await_submit_enabled", AsyncMock(return_value=None)),
        patch("gflow_cli.api.transports.migrated_composer.MigratedComposer._click", fake_click),
        patch("gflow_cli.api.transports._mc_common._recover_images", AsyncMock()) as recover_mock,
    ):
        with pytest.raises(TransportTimeoutError, match="refusing project-grid diff fallback"):
            await composer.submit_images_no_grid_recovery(
                fake_page,  # type: ignore[arg-type]
                req,
            )
    assert events == ["clicked", "on_submitted"]
    recover_mock.assert_not_awaited()


class _FakeBatchClient:
    """Async-capable fake FlowApiClient for parallel batch and count-split unit tests."""

    def __init__(
        self,
        *,
        on_generate: Any,
        on_upload: Any = None,
        visibility: BrowserVisibility = BrowserVisibility.HEADLESS,
    ) -> None:
        self._on_generate = on_generate
        self._on_upload = on_upload
        self.visibility = visibility
        self.upload_calls: list[Path] = []
        self.download_calls: list[tuple[str, Path]] = []

    async def __aenter__(self) -> _FakeBatchClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def create_project(self, title: str) -> ProjectInfo:
        return ProjectInfo(project_id="proj-parallel", title=title)

    async def upload_reference(self, project_id: str, path: Path) -> ImageRef:
        _ = project_id
        self.upload_calls.append(path)
        if self._on_upload is not None:
            return await self._on_upload(path)
        return ImageRef(name=f"uploaded-{len(self.upload_calls)}", display_name=path.name)

    async def generate_image(
        self, *, project_id: str, req: GenerateImageRequest, **_kw: Any
    ) -> GeneratedImage:
        imgs = await self._on_generate(project_id, req)
        return imgs[0]

    async def generate_images_batch(
        self, *, project_id: str, req: GenerateImageRequest, count: int, **_kw: Any
    ) -> list[GeneratedImage]:
        _ = count
        return await self._on_generate(project_id, req)

    async def download_image(self, img: GeneratedImage, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"img:{img.media_name}".encode())
        self.download_calls.append((img.media_name, target))
        return target


@pytest.mark.asyncio
async def test_run_parallel_image_batch_fans_out_and_dedups_shared_ref(tmp_path: Path) -> None:
    ref_a = tmp_path / "ref_a.png"
    ref_b = tmp_path / "ref_b.png"
    ref_a.write_bytes(b"identical-ref-bytes")
    ref_b.write_bytes(b"identical-ref-bytes")

    active = 0
    max_active = 0

    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.08)
        active -= 1
        return [_img(f"m-{req.prompt}-{i}", req.prompt) for i in range(req.count)]

    client_holder: list[_FakeBatchClient] = []

    def factory(**_kw: Any) -> _FakeBatchClient:
        c = _FakeBatchClient(on_generate=on_generate)
        client_holder.append(c)
        return c

    dir0 = tmp_path / "row0"
    dir1 = tmp_path / "row1"
    prompts = (
        BatchPromptItem(
            text="p0",
            aspect_ratio="1:1",
            model="nano3",
            count=2,
            output_filename="p0",
            index=0,
            ref=str(ref_a),
            output_dir=str(dir0),
            resolution="2k",
        ),
        BatchPromptItem(
            text="p1",
            aspect_ratio="16:9",
            model="nano3",
            count=2,
            output_filename="p1",
            index=1,
            ref=str(ref_b),
            output_dir=str(dir1),
        ),
        BatchPromptItem(
            text="p2",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p2",
            index=2,
            ref=str(ref_a),
        ),
        BatchPromptItem(
            text="p3-child",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p3",
            index=3,
            ref="batch:2",
        ),
    )

    project_sink: list[str] = []
    outcomes = await run_parallel_image_batch(
        profile_dir=tmp_path,
        transport="ui_automation",
        prompts=prompts,
        output_dir=tmp_path / "out",
        continue_on_error=True,
        project_title="test",
        tabs=3,
        client_factory=factory,
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
        resolved_project_sink=project_sink,
    )

    assert project_sink == ["proj-parallel"]
    assert [o.status for o in outcomes] == ["ok", "ok", "ok", "ok"]
    assert max_active >= 2
    # Identical bytes across ref_a and ref_b uploaded ONLY ONCE
    assert len(client_holder[0].upload_calls) == 1
    assert all(p.parent == dir0 for p in outcomes[0].saved_paths)
    assert all(p.parent == dir1 for p in outcomes[1].saved_paths)


@pytest.mark.asyncio
async def test_run_parallel_batch_content_policy_fails_only_one_row_and_cascades_child(
    tmp_path: Path,
) -> None:
    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        await asyncio.sleep(0.02)
        if req.prompt == "bad":
            raise ContentPolicyError(detail="blocked prompt")
        return [_img(f"m-{req.prompt}", req.prompt)]

    prompts = (
        BatchPromptItem(
            text="good-0", aspect_ratio="1:1", model="nano3", count=1, output_filename="p0", index=0
        ),
        BatchPromptItem(
            text="bad", aspect_ratio="1:1", model="nano3", count=1, output_filename="p1", index=1
        ),
        BatchPromptItem(
            text="good-2", aspect_ratio="1:1", model="nano3", count=1, output_filename="p2", index=2
        ),
        BatchPromptItem(
            text="child-of-bad",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p3",
            index=3,
            ref="batch:1",
        ),
    )

    outcomes = await run_parallel_image_batch(
        profile_dir=tmp_path,
        transport="ui_automation",
        prompts=prompts,
        output_dir=tmp_path / "out",
        continue_on_error=True,
        project_title="test",
        tabs=3,
        client_factory=lambda **_kw: _FakeBatchClient(on_generate=on_generate),
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )

    assert [o.status for o in outcomes] == ["ok", "fail", "ok", "skipped"]
    assert outcomes[1].error_type == ContentPolicyError.problem_type
    assert outcomes[1].next_action == ContentPolicyError.next_action
    assert "parent row 1 failed" in (outcomes[3].error or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_exc",
    [
        RateLimitError(detail="rate limited", status=429),
        WafRejectionError(detail="PUBLIC_ERROR_UNUSUAL_ACTIVITY"),
        AuthExpiredError(detail="session expired"),
    ],
)
async def test_run_parallel_batch_stop_dispatch_drains_in_flight_without_losing_images(
    tmp_path: Path, stop_exc: Exception
) -> None:
    in_flight_started = asyncio.Event()
    dispatched: list[str] = []

    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        dispatched.append(req.prompt)
        if req.prompt == "slow-in-flight":
            in_flight_started.set()
            await asyncio.sleep(0.12)
            return [_img("m-slow", req.prompt)]
        if req.prompt == "triggers-stop":
            await in_flight_started.wait()
            await asyncio.sleep(0.02)
            raise stop_exc
        return [_img(f"m-{req.prompt}", req.prompt)]

    prompts = (
        BatchPromptItem(
            text="slow-in-flight",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p0",
            index=0,
        ),
        BatchPromptItem(
            text="triggers-stop",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p1",
            index=1,
        ),
        BatchPromptItem(
            text="queued-never-run-a",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p2",
            index=2,
        ),
        BatchPromptItem(
            text="queued-never-run-b",
            aspect_ratio="1:1",
            model="nano3",
            count=1,
            output_filename="p3",
            index=3,
        ),
    )

    outcomes = await run_parallel_image_batch(
        profile_dir=tmp_path,
        transport="ui_automation",
        prompts=prompts,
        output_dir=tmp_path / "out",
        continue_on_error=True,
        project_title="test",
        tabs=2,
        client_factory=lambda **_kw: _FakeBatchClient(on_generate=on_generate),
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )

    # Row 0 finished cleanly & saved its image despite Row 1 triggering stop-dispatch!
    assert outcomes[0].status == "ok"
    assert len(outcomes[0].saved_paths) == 1
    assert outcomes[0].saved_paths[0].is_file()
    assert outcomes[1].status == "fail"
    assert outcomes[2].status == "skipped"
    assert outcomes[3].status == "skipped"
    assert "queued-never-run-a" not in dispatched
    assert "queued-never-run-b" not in dispatched


@pytest.mark.asyncio
async def test_run_single_prompt_multi_tab_splits_10_into_4_4_2_and_detects_duplicates(
    tmp_path: Path,
) -> None:
    chunk_sizes: list[int] = []
    seq = 0

    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        nonlocal seq
        chunk_sizes.append(req.count)
        await asyncio.sleep(0.03)
        out = []
        for _ in range(req.count):
            seq += 1
            out.append(_img(f"split-{seq}", req.prompt))
        return out

    client = _FakeBatchClient(on_generate=on_generate)
    req = GenerateImageRequest(
        prompt="hero shot", aspect=Aspect.SQUARE, model=Model.from_cli("nano3")
    )
    images, saved, first_err = await run_single_prompt_multi_tab(
        client=client,
        project=ProjectInfo(project_id="proj-1", title="t"),
        req=req,
        count=10,
        tabs=3,
        out=tmp_path / "out",
        output_root=tmp_path / "out",
        output_file=None,
        transport="ui_automation",
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )

    assert sorted(chunk_sizes) == [2, 4, 4]
    assert len(images) == 10
    assert len(saved) == 10
    assert first_err is None
    assert all(p.is_file() for p in saved)

    # Duplicate media_name across parallel tabs must raise MediaAttributionError!
    dup_client = _FakeBatchClient(
        on_generate=lambda _pid, r: asyncio.sleep(
            0.01, result=[_img("dup-id") for _ in range(r.count)]
        )
    )
    with pytest.raises(MediaAttributionError, match="duplicate media id"):
        await run_single_prompt_multi_tab(
            client=dup_client,
            project=ProjectInfo(project_id="proj-1", title="t"),
            req=req,
            count=8,
            tabs=2,
            out=tmp_path / "dup",
            output_root=tmp_path / "dup",
            output_file=None,
            transport="ui_automation",
            jitter_range=(0.0, 0.0),
            explicit_jitter=True,
        )


def test_parse_run_config_supports_resolution_and_output_dir(tmp_path: Path) -> None:
    cfg = tmp_path / "run.json"
    cfg.write_text(
        json.dumps(
            {
                "profile": "ultra",
                "project": "proj-1",
                "prompts": [
                    {
                        "text": "A portrait",
                        "model": "nano3",
                        "aspect_ratio": "1:1",
                        "count": 4,
                        "resolution": "2k",
                        "output_dir": str(tmp_path / "row_out"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    parsed = BatchConfig.from_json_path(cfg)
    assert parsed.prompts[0].resolution == "2k"
    assert parsed.prompts[0].output_dir == str(tmp_path / "row_out")


def test_cli_run_tabs_json_and_t2i_i2i_count_split_validation(tmp_path: Path) -> None:
    runner = CliRunner()

    # Without --tabs, --count 10 must be rejected (preserves upstream validation)
    res_no_tabs = runner.invoke(cli, ["image", "t2i", "a cat", "--count", "10"])
    assert res_no_tabs.exit_code == 2
    assert "--tabs" in res_no_tabs.output

    # Multi-prompt t2i with --count > 4 is rejected cleanly
    res_multi_high = runner.invoke(
        cli, ["image", "t2i", "cat", "dog", "--count", "6", "--tabs", "3"]
    )
    assert res_multi_high.exit_code == 2

    # batch_run_json_payload serializes machine-readable receipt
    item = BatchPromptItem(
        text="hi", aspect_ratio="1:1", model="nano3", count=2, output_filename="p0", index=0
    )
    from gflow_cli.image_batch import BatchOutcome

    payload = batch_run_json_payload(
        outcomes=[
            BatchOutcome(
                index=0,
                prompt=item,
                status="ok",
                images=[_img("m1")],
                saved_paths=[tmp_path / "m1.png"],
                route="migrated",
                visibility="headless",
                elapsed_ms=321,
            )
        ],
        project_id="proj-1",
        tabs=3,
        visibility="headless",
    )
    assert payload["command"] == "run"
    assert payload["project_id"] == "proj-1"
    assert payload["tabs"] == 3
    assert payload["results"][0]["images"][0]["media_name"] == "m1"
    assert payload["results"][0]["elapsed_ms"] == 321


def test_cli_run_tabs_json_emits_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "run.json"
    cfg.write_text(
        json.dumps(
            {
                "profile": "ultra",
                "project": "proj-1",
                "prompts": [
                    {"text": "Prompt A", "model": "nano3", "aspect_ratio": "1:1", "count": 2},
                    {"text": "Prompt B", "model": "nano3", "aspect_ratio": "16:9", "count": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    from gflow_cli.image_batch import BatchOutcome

    captured: dict[str, Any] = {}

    async def fake_run_image_batch(**kwargs: Any) -> list[BatchOutcome]:
        captured.update(kwargs)
        sink = kwargs.get("resolved_project_sink")
        if sink is not None:
            sink.append("proj-1")
        prompts = kwargs["prompts"]
        return [
            BatchOutcome(
                index=p.index,
                prompt=p,
                status="ok",
                images=[_img(f"m-{p.index}")],
                saved_paths=[tmp_path / f"p{p.index}.png"],
                route="migrated",
                visibility="headless",
                elapsed_ms=400,
            )
            for p in prompts
        ]

    monkeypatch.setattr("gflow_cli.cli_run.run_image_batch", fake_run_image_batch)
    monkeypatch.setattr("gflow_cli.cli_run._make_provider_dir", lambda _name: tmp_path)

    runner = CliRunner()
    res = runner.invoke(cli, ["run", "--config", str(cfg), "--tabs", "3", "--json"])
    assert res.exit_code == 0, res.output
    assert captured["tabs"] == 3
    data = json.loads(res.output)
    assert data["command"] == "run"
    assert data["project_id"] == "proj-1"
    assert data["tabs"] == 3
    assert len(data["results"]) == 2


def test_cli_t2i_multi_prompt_and_single_prompt_split_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gflow_cli.image_batch import BatchOutcome

    batch_calls: list[dict[str, Any]] = []

    async def fake_run_image_batch(**kwargs: Any) -> list[BatchOutcome]:
        batch_calls.append(kwargs)
        return [
            BatchOutcome(index=p.index, prompt=p, status="ok", images=[_img(f"m-{p.index}")])
            for p in kwargs["prompts"]
        ]

    monkeypatch.setattr("gflow_cli.cli_image.run_image_batch", fake_run_image_batch)
    monkeypatch.setattr("gflow_cli.cli_image._make_provider_dir", lambda _name: tmp_path)
    monkeypatch.setattr("gflow_cli.cli_image._resolve_profile", lambda _p: "ultra")

    runner = CliRunner()
    res_batch = runner.invoke(cli, ["image", "t2i", "cat", "dog", "--tabs", "3"])
    assert res_batch.exit_code == 0, res_batch.output
    assert batch_calls[0]["tabs"] == 3

    split_calls: list[dict[str, Any]] = []

    async def fake_run_t2i(**kwargs: Any) -> None:
        split_calls.append(kwargs)

    monkeypatch.setattr("gflow_cli.cli_image._run_t2i", fake_run_t2i)
    res_split = runner.invoke(cli, ["image", "t2i", "hero shot", "--count", "10", "--tabs", "3"])
    assert res_split.exit_code == 0, res_split.output
    assert split_calls[0]["count"] == 10
    assert split_calls[0]["tabs"] == 3
    assert split_calls[0]["req"].count == 4

    i2i_calls: list[dict[str, Any]] = []

    async def fake_run_i2i(**kwargs: Any) -> None:
        i2i_calls.append(kwargs)

    ref_file = tmp_path / "ref.png"
    ref_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr("gflow_cli.cli_image._run_i2i", fake_run_i2i)
    res_i2i = runner.invoke(
        cli, ["image", "i2i", "restyle", "--ref", str(ref_file), "--count", "10", "--tabs", "3"]
    )
    assert res_i2i.exit_code == 0, res_i2i.output
    assert i2i_calls[0]["count"] == 10
    assert i2i_calls[0]["tabs"] == 3


@pytest.mark.asyncio
async def test_single_prompt_split_stop_dispatch_preserves_in_flight_chunks(
    tmp_path: Path,
) -> None:
    started_zero = asyncio.Event()
    dispatched_chunks = 0

    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        nonlocal dispatched_chunks
        dispatched_chunks += 1
        call_no = dispatched_chunks
        if call_no == 1:
            started_zero.set()
            await asyncio.sleep(0.10)
            return [_img(f"ok-{i}", req.prompt) for i in range(req.count)]
        await started_zero.wait()
        await asyncio.sleep(0.02)
        raise RateLimitError(detail="429", status=429)

    client = _FakeBatchClient(on_generate=on_generate)
    req = GenerateImageRequest(
        prompt="split stop", aspect=Aspect.SQUARE, model=Model.from_cli("nano3")
    )
    images, saved, first_err = await run_single_prompt_multi_tab(
        client=client,
        project=ProjectInfo(project_id="proj-1", title="t"),
        req=req,
        count=16,  # 4+4+4+4 across 2 tabs
        tabs=2,
        out=tmp_path / "out",
        output_root=tmp_path / "out",
        output_file=None,
        transport="ui_automation",
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )
    assert len(images) == 4
    assert len(saved) == 4
    assert all(p.is_file() for p in saved)
    assert isinstance(first_err, RateLimitError)
    assert dispatched_chunks == 2


def test_status_wire_baseline_read_false_rejects_foreign_tile_fallback() -> None:
    from gflow_cli.api.transports._mc_submit_observe import (
        _StatusRecord,
        _StatusWire,
        _VerdictTracker,
    )

    loop = asyncio.new_event_loop()
    try:
        req = GenerateImageRequest(prompt="p", aspect=Aspect.SQUARE, model=Model.from_cli("nano3"))
        wire = _StatusWire(
            req,
            loop.create_future(),
            loop.create_future(),
            _VerdictTracker(guarded=False),
            asyncio.Event(),
            known=set(),
            attached=(),
            baseline_read=False,
        )
        wire.submit_reply_read = True
        wire.projects.add("11111111-1111-1111-1111-111111111111")
        wire.submit_ids.add("11111111-1111-1111-1111-111111111111")

        foreign = _StatusRecord(
            "iFxMud",
            _img("22222222-2222-2222-2222-222222222222", "other tab"),
            "11111111-1111-1111-1111-111111111111",
        )
        assert wire._is_this_runs(foreign) is False  # noqa: SLF001

        own_id = "44444444-4444-4444-4444-444444444444"
        wire.submit_ids.add(own_id)
        mine = _StatusRecord(
            "iFxMud",
            _img(own_id, "p"),
            "11111111-1111-1111-1111-111111111111",
        )
        assert wire._is_this_runs(mine) is True  # noqa: SLF001
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_checkout_pooled_page_avoids_direct_transport_page() -> None:
    assert multi_tab_client_settings(Settings(), tabs=3, transport="ui_automation").concurrency == 3
    assert multi_tab_client_settings(Settings(), tabs=3, transport="direct_http").concurrency == 4
    assert multi_tab_client_settings(Settings(), tabs=3, transport=None).concurrency == 4

    p0, p1, p2 = object(), object(), object()
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=3)
    for p in (p0, p1, p2):
        q.put_nowait(p)

    class _FakePoolClient:
        _page = p0
        _pages = [p0, p1, p2]

        async def _checkout_page(self) -> Any:
            return await q.get()

        def _checkin_page(self, page: Any) -> None:
            q.put_nowait(page)

    client = _FakePoolClient()
    chosen = await _checkout_pooled_page(client, avoid_transport_page=True)
    assert chosen is p1
    client._checkin_page(chosen)
    assert q.qsize() == 3


@pytest.mark.asyncio
async def test_run_parallel_batch_detects_cross_tab_duplicate_media_id_without_recorder(
    tmp_path: Path,
) -> None:
    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        await asyncio.sleep(0.01)
        return [_img("same-media-id", req.prompt)]

    prompts = (
        BatchPromptItem(
            text="a", aspect_ratio="1:1", model="nano3", count=1, output_filename="p0", index=0
        ),
        BatchPromptItem(
            text="b", aspect_ratio="1:1", model="nano3", count=1, output_filename="p1", index=1
        ),
    )
    outcomes = await run_parallel_image_batch(
        profile_dir=tmp_path,
        transport="ui_automation",
        prompts=prompts,
        output_dir=tmp_path / "out",
        continue_on_error=True,
        project_title="test",
        tabs=2,
        client_factory=lambda **_kw: _FakeBatchClient(on_generate=on_generate),
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )
    statuses = sorted(o.status for o in outcomes)
    assert statuses == ["fail", "ok"]
    failed = next(o for o in outcomes if o.status == "fail")
    assert "MediaAttributionError" in (failed.error or "")


@pytest.mark.asyncio
async def test_single_prompt_split_mid_download_failure_preserves_saved_and_prefix_order(
    tmp_path: Path,
) -> None:
    seq = 0

    async def on_generate(_pid: str, req: GenerateImageRequest) -> list[GeneratedImage]:
        nonlocal seq
        out = []
        for _ in range(req.count):
            seq += 1
            out.append(_img(f"m-{seq}", req.prompt))
        return out

    class _FlakyDownloadClient(_FakeBatchClient):
        async def download_image(self, img: GeneratedImage, target: Path) -> Path:
            if img.media_name in {"m-6", "m-7", "m-8"}:
                raise NetworkError(detail="CDN reset")
            return await super().download_image(img, target)

    client = _FlakyDownloadClient(on_generate=on_generate)
    req = GenerateImageRequest(prompt="mug", aspect=Aspect.SQUARE, model=Model.from_cli("nano3"))
    images, saved, first_err = await run_single_prompt_multi_tab(
        client=client,
        project=ProjectInfo(project_id="proj-1", title="t"),
        req=req,
        count=8,
        tabs=2,
        out=tmp_path / "out",
        output_root=tmp_path / "out",
        output_file=None,
        transport="ui_automation",
        jitter_range=(0.0, 0.0),
        explicit_jitter=True,
    )
    assert len(images) == 8
    assert len(saved) == 5
    # Saved images must form a strict prefix matching saved_paths; missing trail behind.
    assert [img.media_name for img in images[len(saved) :]] == ["m-6", "m-7", "m-8"]
    assert all(p.is_file() for p in saved)
    assert isinstance(first_err, NetworkError)


def test_cli_t2i_split_partial_rate_limit_emits_saved_json_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved_file = tmp_path / "m1.png"
    saved_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 9000)

    async def fake_split(**_kw: Any) -> tuple[list[GeneratedImage], list[Path], Exception | None]:
        return (
            [_img("m1", "hero")],
            [saved_file],
            RateLimitError(detail="429 too many requests", status=429),
        )

    class _FakeClient:
        visibility = BrowserVisibility.HEADLESS

        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class _FakeRecorder:
        def verify_media_attribution(self, **_kw: Any) -> None:
            return None

        def record_generated_images(self, **_kw: Any) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr("gflow_cli.cli_image.FlowApiClient", _FakeClient)
    monkeypatch.setattr("gflow_cli.cli_image.run_single_prompt_multi_tab", fake_split)
    monkeypatch.setattr(
        "gflow_cli.cli_image._resolve_project",
        AsyncMock(return_value=(ProjectInfo(project_id="proj-1", title="t"), False)),
    )
    monkeypatch.setattr("gflow_cli.cli_image.OperationRecorder.open", lambda _s: _FakeRecorder())
    monkeypatch.setattr("gflow_cli.cli_image._make_provider_dir", lambda _name: tmp_path)
    monkeypatch.setattr("gflow_cli.cli_image._resolve_profile", lambda _p: "ultra")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["image", "t2i", "hero", "--count", "8", "--tabs", "2", "--project", "proj-1", "--json"],
    )
    assert res.exit_code == 4, res.output
    data = json.loads(res.output)
    assert data["count"] == 1
    assert data["images"][0]["media_name"] == "m1"
    assert data["error"]["class"] == "RateLimitError"
    assert data["error"]["next_action"] == "retry_after"
    assert any(w["type"] == "split_partial_error" for w in data["warnings"])


def test_cli_image_batch_tabs_and_run_config_json_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gflow_cli.image_batch import BatchOutcome

    manifest = tmp_path / "prompts.json"
    manifest.write_text(json.dumps([{"text": "a"}, {"text": "b"}]), encoding="utf-8")
    calls: list[dict[str, Any]] = []

    async def fake_run_image_batch(**kwargs: Any) -> list[BatchOutcome]:
        calls.append(kwargs)
        return [
            BatchOutcome(index=p.index, prompt=p, status="ok", images=[_img(f"m-{p.index}")])
            for p in kwargs["prompts"]
        ]

    monkeypatch.setattr("gflow_cli.cli_image.run_image_batch", fake_run_image_batch)
    monkeypatch.setattr("gflow_cli.cli_image._make_provider_dir", lambda _name: tmp_path)
    monkeypatch.setattr("gflow_cli.cli_image._resolve_profile", lambda _p: "ultra")

    runner = CliRunner()
    res = runner.invoke(cli, ["image", "batch", str(manifest), "--tabs", "3"])
    assert res.exit_code == 0, res.output
    assert calls[0]["tabs"] == 3

    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(json.dumps({"unknown_key": 1, "prompts": [{"text": "x"}]}), encoding="utf-8")
    res_bad = runner.invoke(cli, ["run", "--config", str(bad_cfg), "--json"])
    assert res_bad.exit_code != 0
    err_data = json.loads(res_bad.output)
    assert err_data["status"] == "fail"
    assert err_data["error"]["class"] == "ConfigurationError"
