"""Unit tests for safe, isolated CDP attach mode."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gflow_cli.api._flow_session import RelaunchFailed
from gflow_cli.api.client import FlowApiClient
from gflow_cli.api.submit_policy import BrowserVisibility
from gflow_cli.cdp_attach import (
    close_cdp_resources,
    connect_cdp_pages,
    get_cdp_state,
    resolve_cdp_endpoint,
)
from gflow_cli.config import Settings
from gflow_cli.errors import ConfigurationError
from gflow_cli.headless_launch import install_static_asset_blocker_on_page
from gflow_cli.multi_tab import multi_tab_client_settings, multi_tab_visibility


class _FakePage:
    def __init__(self, name: str) -> None:
        self.name = name
        self.closed = False
        self.brought_to_front = False
        self.routes: list[Any] = []
        self.listeners: list[tuple[str, Any]] = []

    async def close(self) -> None:
        self.closed = True

    async def bring_to_front(self) -> None:
        self.brought_to_front = True

    async def route(self, pattern: str, handler: Any) -> None:
        self.routes.append((pattern, handler))

    async def unroute(self, pattern: str, handler: Any) -> None:
        self.routes.remove((pattern, handler))

    def on(self, event: str, handler: Any) -> None:
        self.listeners.append((event, handler))

    def remove_listener(self, event: str, handler: Any) -> None:
        self.listeners.remove((event, handler))


class _FakePageInfo:
    def __init__(self, page: _FakePage) -> None:
        self.value = self._get(page)

    async def _get(self, page: _FakePage) -> _FakePage:
        return page


class _FakeCdpSession:
    def __init__(self, context: _FakeContext) -> None:
        self.context = context
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.detached = False

    async def send(self, method: str, params: dict[str, Any]) -> None:
        self.commands.append((method, params))
        if method == "Target.createTarget":
            page = _FakePage(f"owned-{len(self.context.created)}")
            self.context.created.append(page)
            self.context.pages.append(page)
            self.context.pending_page = page

    async def detach(self) -> None:
        self.detached = True


class _FakeContext:
    def __init__(self, existing: list[_FakePage]) -> None:
        self.pages: list[_FakePage] = list(existing)
        self.created: list[_FakePage] = []
        self.pending_page: _FakePage | None = None
        self.closed = False
        self.init_scripts: list[str] = []
        self.routes: list[Any] = []
        self.listeners: list[tuple[str, Any]] = []

    @asynccontextmanager
    async def expect_page(self):
        info = MagicMock()
        yield info
        assert self.pending_page is not None
        page = self.pending_page
        self.pending_page = None

        async def _val() -> _FakePage:
            return page

        info.value = _val()

    async def new_page(self) -> _FakePage:
        page = _FakePage(f"new-page-{len(self.created)}")
        self.created.append(page)
        self.pages.append(page)
        return page

    async def close(self) -> None:
        self.closed = True

    async def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    async def route(self, pattern: str, handler: Any) -> None:
        self.routes.append((pattern, handler))

    def on(self, event: str, handler: Any) -> None:
        self.listeners.append((event, handler))


class _FakeBrowser:
    def __init__(self, context: _FakeContext) -> None:
        self.contexts = [context]
        self.closed = False
        self.session = _FakeCdpSession(context)

    async def new_browser_cdp_session(self) -> _FakeCdpSession:
        return self.session

    async def close(self) -> None:
        self.closed = True


def test_resolve_cdp_endpoint_auto_reads_devtools_active_port(tmp_path: Path) -> None:
    port_file = tmp_path / "DevToolsActivePort"
    port_file.write_text("9222\n/devtools/browser/abc-123\n", encoding="utf-8")
    with patch("gflow_cli.cdp_attach.default_devtools_port_files", return_value=[port_file]):
        assert resolve_cdp_endpoint("auto") == "ws://127.0.0.1:9222/devtools/browser/abc-123"


def test_resolve_cdp_endpoint_file_path(tmp_path: Path) -> None:
    port_file = tmp_path / "port"
    port_file.write_text("45123\ndevtools/browser/xyz\n", encoding="utf-8")
    assert resolve_cdp_endpoint(str(port_file)) == "ws://127.0.0.1:45123/devtools/browser/xyz"


def test_resolve_cdp_endpoint_auto_missing_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    with patch("gflow_cli.cdp_attach.default_devtools_port_files", return_value=[missing]):
        with pytest.raises(ConfigurationError, match="DevToolsActivePort"):
            resolve_cdp_endpoint("auto")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:9222",
        "http://localhost:9222",
        "ws://127.0.0.1:9222/devtools/browser/1",
        "ws://[::1]:9222/devtools/browser/1",
    ],
)
def test_resolve_cdp_endpoint_accepts_loopback_urls(url: str) -> None:
    assert resolve_cdp_endpoint(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:9222",
        "ws://192.168.1.10:9222/devtools/browser/1",
        "http://0.0.0.0:9222",
        "ftp://127.0.0.1:9222",
    ],
)
def test_resolve_cdp_endpoint_rejects_non_loopback_or_bad_scheme(url: str) -> None:
    with pytest.raises(ConfigurationError):
        resolve_cdp_endpoint(url)


def test_connect_cdp_pages_uses_new_window_and_closes_only_owned_pages() -> None:
    user_tab = _FakePage("user-gmail")
    context = _FakeContext([user_tab])
    browser = _FakeBrowser(context)
    pw = MagicMock()
    pw.chromium.connect_over_cdp = AsyncMock(return_value=browser)

    async def _run() -> None:
        attached_browser, attached_ctx, owned = await connect_cdp_pages(
            pw, "ws://127.0.0.1:9222/devtools/browser/1", count=3, new_window=True
        )
        assert attached_browser is browser
        assert attached_ctx is context
        assert len(owned) == 3
        assert user_tab not in owned
        assert owned[0].brought_to_front is False
        assert browser.session.detached is True
        create_params = [
            params
            for method, params in browser.session.commands
            if method == "Target.createTarget"
        ]
        assert create_params == [
            {"url": "about:blank", "newWindow": True, "background": True},
            {"url": "about:blank", "newWindow": False, "background": True},
            {"url": "about:blank", "newWindow": False, "background": True},
        ]

        await close_cdp_resources(owned, attached_browser)
        assert all(p.closed for p in owned)
        assert user_tab.closed is False
        assert context.closed is False
        assert browser.closed is True

    asyncio.run(_run())


def test_install_static_asset_blocker_on_page_is_scoped_to_one_page() -> None:
    owned_page = _FakePage("owned")
    user_page = _FakePage("user")

    async def _run() -> None:
        unroute = await install_static_asset_blocker_on_page(owned_page)  # type: ignore[arg-type]
        assert len(owned_page.routes) == 1
        assert len(user_page.routes) == 0
        await unroute()
        assert len(owned_page.routes) == 0

    asyncio.run(_run())


def test_client_cdp_attach_skips_lease_and_context_mutations_and_refuses_relaunch(
    tmp_path: Path,
) -> None:
    user_tab = _FakePage("user-tab")
    context = _FakeContext([user_tab])
    browser = _FakeBrowser(context)
    settings = Settings(
        cdp_url="ws://127.0.0.1:9222/devtools/browser/test",
        cdp_new_window=True,
        concurrency=2,
        block_static_assets=True,
    )

    fake_pw = MagicMock()
    fake_pw.chromium.connect_over_cdp = AsyncMock(return_value=browser)
    fake_pw.stop = AsyncMock()
    fake_pw_cm = MagicMock()
    fake_pw_cm.start = AsyncMock(return_value=fake_pw)

    client = FlowApiClient(profile_dir=tmp_path / "unused_profile", settings=settings)

    async def _run() -> None:
        with (
            patch("gflow_cli.api.client.async_playwright", return_value=fake_pw_cm),
            patch.object(client, "_preread_flow_session_cookies", new=AsyncMock()) as preread,
            patch.object(client, "_acquire_lease", new=AsyncMock()) as lease,
            patch.object(client, "_bootstrap_and_resolve_locale", new=AsyncMock()),
            patch.object(client, "_setup_transport", new=AsyncMock()),
        ):
            async with client:
                preread.assert_not_awaited()
                lease.assert_not_awaited()
                cdp_state = get_cdp_state(client)
                assert cdp_state is not None
                assert len(client._pages) == 2
                assert user_tab not in client._pages
                # Context-wide hooks must never be attached on the user's shared Chrome context.
                assert context.init_scripts == []
                assert context.routes == []
                assert context.listeners == []
                # Per-page blocker installed only on owned pages.
                assert all(len(p.routes) == 1 for p in cdp_state.owned_pages)
                assert len(user_tab.routes) == 0
                with pytest.raises(RelaunchFailed, match="CDP-attached"):
                    await client.relaunch(BrowserVisibility.HEADED)
                owned = list(cdp_state.owned_pages)
            assert get_cdp_state(client) is None
            assert all(p.closed for p in owned)
            assert user_tab.closed is False
            assert context.closed is False
            assert browser.closed is True
            fake_pw.stop.assert_awaited_once()

    asyncio.run(_run())


def test_multi_tab_helpers_preserve_cdp_settings_and_report_headed() -> None:
    base = Settings(cdp_url="auto", cdp_new_window=True)
    assert multi_tab_visibility(base) == BrowserVisibility.HEADED
    copied = multi_tab_client_settings(base, tabs=3, transport="ui_automation")
    assert copied.cdp_url == "auto"
    assert copied.cdp_new_window is True
    assert copied.concurrency == 3


def test_connect_cdp_pages_wraps_connection_error() -> None:
    pw = MagicMock()
    pw.chromium.connect_over_cdp = AsyncMock(side_effect=RuntimeError("ECONNREFUSED"))

    async def _run() -> None:
        with pytest.raises(ConfigurationError, match="Could not connect to Chrome CDP"):
            await connect_cdp_pages(pw, "ws://127.0.0.1:9222/devtools/browser/1", count=1)

    asyncio.run(_run())
