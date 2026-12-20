"""Unit tests for headless-first Chrome launch flags, headless-shell opt-in, and asset blocking."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from gflow_cli.api.client import FlowApiClient
from gflow_cli.api.submit_policy import BrowserVisibility
from gflow_cli.config import Settings
from gflow_cli.errors import ConfigurationError
from gflow_cli.headless_launch import (
    LEAN_CHROMIUM_ARGS,
    extra_launch_args,
    install_static_asset_blocker,
    resolve_headless_identity,
    should_block_static_request,
)


def test_resolve_headless_identity_chrome_profile(tmp_path: Path) -> None:
    (tmp_path / ".gflow_browser_strategy").write_text("chrome\n", encoding="utf-8")
    identity = resolve_headless_identity(tmp_path, headless=True, headless_mode="chrome")
    assert identity.get("channel") == "chrome" or identity.get("executable_path")


def test_resolve_headless_identity_chromium_shell_allows_fresh_profile(tmp_path: Path) -> None:
    identity = resolve_headless_identity(
        tmp_path, headless=True, headless_mode="chromium_headless_shell"
    )
    assert identity == {"channel": None}


def test_resolve_headless_identity_chromium_shell_refuses_chrome_profile(tmp_path: Path) -> None:
    (tmp_path / ".gflow_browser_strategy").write_text("chrome\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="chromium_headless_shell"):
        resolve_headless_identity(tmp_path, headless=True, headless_mode="chromium_headless_shell")


def test_extra_launch_args_empty_when_lean_disabled() -> None:
    assert (
        extra_launch_args(
            headless=True, headless_mode="chrome", lean_browser=False, channel="chrome"
        )
        == []
    )
    assert (
        extra_launch_args(
            headless=False, headless_mode="chrome", lean_browser=False, channel="chrome"
        )
        == []
    )


def test_extra_launch_args_headless_new_for_chrome_lean() -> None:
    args = extra_launch_args(
        headless=True, headless_mode="chrome", lean_browser=True, channel="chrome"
    )
    assert args[0] == "--headless=new"
    for flag in LEAN_CHROMIUM_ARGS:
        assert flag in args


def test_extra_launch_args_skips_headless_new_for_shell_and_headed() -> None:
    shell_args = extra_launch_args(
        headless=True, headless_mode="chromium_headless_shell", lean_browser=True, channel=None
    )
    assert "--headless=new" not in shell_args
    assert list(LEAN_CHROMIUM_ARGS) == shell_args

    headed_args = extra_launch_args(
        headless=False, headless_mode="chrome", lean_browser=True, channel="chrome"
    )
    assert "--headless=new" not in headed_args
    assert list(LEAN_CHROMIUM_ARGS) == headed_args


@pytest.mark.parametrize(
    ("url", "resource_type", "expected"),
    [
        ("https://fonts.gstatic.com/s/roboto/v30/font.woff2", "font", True),
        ("https://fonts.gstatic.com/s/materialsymbolsoutlined/v210/symbols.woff2", "font", False),
        ("https://fonts.googleapis.com/icon?family=Material+Icons", "font", False),
        ("https://cdn.example.com/preview.mp4", "media", True),
        ("https://storage.googleapis.com/aisandbox/clip.mp4", "media", False),
        ("https://lh3.google.com/asb/preview", "media", False),
        ("https://www.google-analytics.com/g/collect", "fetch", True),
        ("https://region1.analytics.google.com/g/collect", "xhr", True),
        ("https://stats.g.doubleclick.net/j/collect", "script", True),
        ("https://www.googletagmanager.com/gtag/js", "script", True),
        # Protected Flow / Google / reCAPTCHA / GCS endpoints must NEVER be blocked
        ("https://flow.google.com/fx/project/abc", "document", False),
        ("https://flow.google.com/_/FlowAppUi/data/batchexecute", "xhr", False),
        ("https://flow.google.com/preview.mp4", "media", False),
        ("https://labs.google/fx/api/auth/session", "fetch", False),
        ("https://www.google.com/recaptcha/enterprise.js", "script", False),
        ("https://www.gstatic.com/recaptcha/releases/abc/recaptcha.js", "script", False),
        ("https://storage.googleapis.com/aisandbox/output.png", "image", False),
        ("https://lh3.googleusercontent.com/a/avatar", "image", False),
        ("https://flow.google.com/static/app.css", "stylesheet", False),
        ("https://flow.google.com/static/app.js", "script", False),
    ],
)
def test_should_block_static_request_matrix(url: str, resource_type: str, expected: bool) -> None:
    assert should_block_static_request(url, resource_type) is expected


@pytest.mark.asyncio
async def test_install_static_asset_blocker_routes_requests() -> None:
    handlers: list[Any] = []
    unrouted: list[Any] = []

    class _FakeContext:
        async def route(self, pattern: str, handler: Any) -> None:
            assert pattern == "**/*"
            handlers.append(handler)

        async def unroute(self, pattern: str, handler: Any) -> None:
            unrouted.append((pattern, handler))

    class _FakeRequest:
        def __init__(self, url: str, resource_type: str) -> None:
            self.url = url
            self.resource_type = resource_type

    class _FakeRoute:
        def __init__(self, url: str, resource_type: str) -> None:
            self.request = _FakeRequest(url, resource_type)
            self.abort = AsyncMock()
            self.fallback = AsyncMock()

    uninstall = await install_static_asset_blocker(_FakeContext())  # type: ignore[arg-type]
    assert len(handlers) == 1

    blocked = _FakeRoute("https://fonts.gstatic.com/foo.woff2", "font")
    await handlers[0](blocked)
    blocked.abort.assert_awaited_once()
    blocked.fallback.assert_not_awaited()

    allowed = _FakeRoute("https://flow.google.com/_/FlowAppUi/data/batchexecute", "xhr")
    await handlers[0](allowed)
    allowed.fallback.assert_awaited_once()
    allowed.abort.assert_not_awaited()

    await uninstall()
    assert unrouted == [("**/*", handlers[0])]


def test_flow_api_client_launch_kwargs_headless_chrome_lean(tmp_path: Path) -> None:
    (tmp_path / ".gflow_browser_strategy").write_text("chrome\n", encoding="utf-8")
    settings = Settings(lean_browser=True, headless_mode="chrome")
    client = FlowApiClient(
        profile_dir=tmp_path,
        visibility=BrowserVisibility.HEADLESS,
        settings=settings,
    )
    kwargs = client._persistent_context_kwargs()  # noqa: SLF001
    assert kwargs["headless"] is True
    assert kwargs.get("channel") == "chrome" or kwargs.get("executable_path")
    assert "--headless=new" in kwargs["args"]
    for flag in LEAN_CHROMIUM_ARGS:
        assert flag in kwargs["args"]


def test_flow_api_client_launch_kwargs_headless_shell_opt_in(tmp_path: Path) -> None:
    settings = Settings(lean_browser=True, headless_mode="chromium_headless_shell")
    client = FlowApiClient(
        profile_dir=tmp_path,
        visibility=BrowserVisibility.HEADLESS,
        settings=settings,
    )
    kwargs = client._persistent_context_kwargs()  # noqa: SLF001
    assert kwargs["headless"] is True
    assert kwargs.get("channel") is None
    assert "--headless=new" not in kwargs["args"]
    for flag in LEAN_CHROMIUM_ARGS:
        assert flag in kwargs["args"]
