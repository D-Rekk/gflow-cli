"""Unit and real Playwright integration tests for the gflow CDP Bridge."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from playwright.async_api import async_playwright
from websockets.asyncio.client import connect as ws_connect

from gflow_cli.cdp_attach import connect_cdp_pages, resolve_cdp_endpoint
from gflow_cli.cdp_bridge import (
    DEFAULT_EXTENSION_ID,
    NATIVE_HOST_NAME,
    CdpBridgeServer,
    bridge_status,
    derive_extension_id,
    extension_dir,
    install_native_messaging_host,
    read_live_bridge_endpoint,
    read_native_message,
    uninstall_native_messaging_host,
    write_native_message,
)
from gflow_cli.errors import ConfigurationError


def test_manifest_key_derives_default_extension_id() -> None:
    manifest_path = extension_dir() / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) >= {"debugger", "tabs", "nativeMessaging", "alarms"}
    assert derive_extension_id(manifest["key"]) == DEFAULT_EXTENSION_ID


def test_native_messaging_framing_round_trip() -> None:
    buf = io.BytesIO()
    payload = {"id": 1, "method": "Browser.getVersion", "params": {"ok": True}}
    write_native_message(buf, payload)
    buf.seek(0)
    assert read_native_message(buf) == payload
    assert read_native_message(buf) is None


def test_install_status_uninstall_native_messaging_host(tmp_path: Path) -> None:
    home = tmp_path / "home"
    hosts = tmp_path / "hosts"
    installed = install_native_messaging_host(home=home, hosts_dir=hosts)
    assert installed["host_name"] == NATIVE_HOST_NAME
    manifest_path = Path(installed["manifest_path"])
    launcher_path = Path(installed["launcher_path"])
    assert manifest_path.is_file()
    assert launcher_path.is_file()
    assert launcher_path.stat().st_mode & 0o111

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["allowed_origins"] == [f"chrome-extension://{DEFAULT_EXTENSION_ID}/"]
    assert manifest["path"] == str(launcher_path)

    status = bridge_status(home=home, hosts_dir=hosts)
    assert status["manifest_installed"] is True
    assert status["launcher_installed"] is True
    assert status["bridge_live"] is False

    removed = uninstall_native_messaging_host(home=home, hosts_dir=hosts)
    assert str(manifest_path) in removed["removed"]
    assert str(launcher_path) in removed["removed"]
    assert not manifest_path.exists()
    assert not launcher_path.exists()


def test_resolve_cdp_endpoint_prefers_live_bridge_and_bridge_never_falls_back(
    tmp_path: Path,
) -> None:
    port_file = tmp_path / "DevToolsActivePort"
    port_file.write_text("9222\n/devtools/browser/fallback\n", encoding="utf-8")

    with (
        patch(
            "gflow_cli.cdp_attach.read_live_bridge_endpoint",
            return_value="ws://127.0.0.1:45555/devtools/browser/tok",
        ),
        patch("gflow_cli.cdp_attach.default_devtools_port_files", return_value=[port_file]),
    ):
        assert resolve_cdp_endpoint("auto") == "ws://127.0.0.1:45555/devtools/browser/tok"
        assert resolve_cdp_endpoint("bridge") == "ws://127.0.0.1:45555/devtools/browser/tok"

    with (
        patch("gflow_cli.cdp_attach.read_live_bridge_endpoint", return_value=None),
        patch("gflow_cli.cdp_attach.default_devtools_port_files", return_value=[port_file]),
    ):
        assert resolve_cdp_endpoint("auto") == "ws://127.0.0.1:9222/devtools/browser/fallback"
        with pytest.raises(ConfigurationError, match="not connected"):
            resolve_cdp_endpoint("bridge")


def test_bridge_http_version_token_rejection_and_disconnect_event(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []
    server = CdpBridgeServer(send_to_extension=events.append, home=tmp_path, write_state=True)

    async def _run() -> None:
        ws_url = await server.start()
        try:
            assert read_live_bridge_endpoint(tmp_path) == ws_url

            # HTTP /json/version returns matching ws_url
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            writer.write(
                b"GET /json/version HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            raw_resp = await reader.read()
            writer.close()
            await writer.wait_closed()
            assert b"200 OK" in raw_resp
            assert ws_url.encode("utf-8") in raw_resp

            # Wrong token rejected with 403
            reader2, writer2 = await asyncio.open_connection("127.0.0.1", server.port)
            writer2.write(
                b"GET /devtools/browser/wrong-token HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                b"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            await writer2.drain()
            bad_resp = await reader2.read()
            writer2.close()
            await writer2.wait_closed()
            assert b"403 Forbidden" in bad_resp

            # Round-trip forwarding + client_disconnected on close
            async with ws_connect(ws_url) as ws:
                await ws.send(json.dumps({"id": 7, "method": "Browser.getVersion"}))
                await asyncio.sleep(0.05)
                assert events[0]["id"] == 7
                await server.forward_from_extension({"id": 7, "result": {"product": "Chrome/159"}})
                reply = json.loads(await ws.recv())
                assert reply == {"id": 7, "result": {"product": "Chrome/159"}}
            await asyncio.sleep(0.05)
            assert any(e.get("type") == "client_disconnected" for e in events)
        finally:
            await server.close()
        assert read_live_bridge_endpoint(tmp_path) is None

    asyncio.run(_run())


def test_real_playwright_connect_over_cdp_against_bridge() -> None:
    """Exercise Playwright's actual connect_over_cdp handshake and Target.createTarget."""
    loop_holder: list[asyncio.AbstractEventLoop] = []
    server_holder: list[CdpBridgeServer] = []
    owned_counter = {"n": 0}
    state = {"auto_attach": False, "discover": False, "disconnected": False}
    tab_meta: dict[str, dict[str, Any]] = {}
    browser_sessions: set[str] = set()
    send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def emit(msg: dict[str, Any]) -> None:
        send_queue.put_nowait(msg)

    async def pump_events() -> None:
        while True:
            msg = await send_queue.get()
            await server_holder[0].forward_from_extension(msg)

    def handle_ext(msg: dict[str, Any]) -> None:
        if msg.get("type") == "client_disconnected":
            state["disconnected"] = True
            return
        msg_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        sid = msg.get("sessionId")

        if sid and sid not in browser_sessions:
            if method == "Page.getFrameTree":
                emit(
                    {
                        "id": msg_id,
                        "sessionId": sid,
                        "result": {
                            "frameTree": {
                                "frame": {
                                    "id": f"frame-{sid}",
                                    "loaderId": "loader-1",
                                    "url": "about:blank",
                                    "domainAndRegistry": "",
                                    "securityOrigin": "://",
                                    "mimeType": "text/html",
                                }
                            }
                        },
                    }
                )
            elif method == "Page.close":
                tid = f"tab-{sid.split('-')[1]}"
                tab_meta.pop(tid, None)
                emit(
                    {
                        "method": "Target.detachedFromTarget",
                        "params": {"sessionId": sid, "targetId": tid},
                    }
                )
                emit({"method": "Target.targetDestroyed", "params": {"targetId": tid}})
                emit({"id": msg_id, "sessionId": sid, "result": {}})
            else:
                emit({"id": msg_id, "sessionId": sid, "result": {}})
            return

        reply_extra = {"sessionId": sid} if sid else {}
        if method == "Browser.getVersion":
            emit(
                {
                    "id": msg_id,
                    **reply_extra,
                    "result": {
                        "protocolVersion": "1.3",
                        "product": "Chrome/159.0.0.0",
                        "revision": "",
                        "userAgent": "Mozilla/5.0 Chrome/159.0.0.0",
                        "jsVersion": "",
                    },
                }
            )
        elif method == "Target.getTargetInfo":
            emit(
                {
                    "id": msg_id,
                    **reply_extra,
                    "result": {
                        "targetInfo": {
                            "targetId": "browser",
                            "type": "browser",
                            "title": "",
                            "url": "",
                            "attached": True,
                            "canAccessOpener": False,
                        }
                    },
                }
            )
        elif method == "Target.attachToBrowserTarget":
            bsid = "browser-sess-1"
            browser_sessions.add(bsid)
            emit({"id": msg_id, **reply_extra, "result": {"sessionId": bsid}})
        elif method == "Target.detachFromTarget" and params.get("sessionId") in browser_sessions:
            dsid = params["sessionId"]
            browser_sessions.discard(dsid)
            emit(
                {
                    "method": "Target.detachedFromTarget",
                    "params": {"sessionId": dsid, "targetId": "browser"},
                }
            )
            emit({"id": msg_id, **reply_extra, "result": {}})
        elif method == "Target.setAutoAttach":
            state["auto_attach"] = bool(params.get("autoAttach"))
            emit({"id": msg_id, **reply_extra, "result": {}})
        elif method == "Target.setDiscoverTargets":
            state["discover"] = bool(params.get("discover"))
            emit({"id": msg_id, **reply_extra, "result": {}})
        elif method == "Target.getBrowserContexts":
            emit({"id": msg_id, **reply_extra, "result": {"browserContextIds": []}})
        elif method == "Target.getTargets":
            emit({"id": msg_id, **reply_extra, "result": {"targetInfos": list(tab_meta.values())}})
        elif method == "Target.createTarget":
            owned_counter["n"] += 1
            num = owned_counter["n"]
            tid = f"tab-{num}"
            new_sid = f"sess-{num}"
            info = {
                "targetId": tid,
                "type": "page",
                "title": "",
                "url": params.get("url") or "about:blank",
                "attached": True,
                "canAccessOpener": False,
                "browserContextId": "default",
            }
            tab_meta[tid] = info
            if state["discover"]:
                emit({"method": "Target.targetCreated", "params": {"targetInfo": info}})
            if state["auto_attach"]:
                emit(
                    {
                        "method": "Target.attachedToTarget",
                        "params": {
                            "sessionId": new_sid,
                            "targetInfo": info,
                            "waitingForDebugger": False,
                        },
                    }
                )
            emit({"id": msg_id, **reply_extra, "result": {"targetId": tid}})
        elif method == "Storage.getCookies":
            state["get_cookies_calls"] = state.get("get_cookies_calls", 0) + 1
            emit(
                {
                    "id": msg_id,
                    **reply_extra,
                    "result": {
                        "cookies": [
                            {
                                "name": "SID",
                                "value": "tok",
                                "domain": ".google.com",
                                "path": "/",
                                "expires": -1,
                                "size": 6,
                                "httpOnly": True,
                                "secure": True,
                                "session": True,
                            }
                        ]
                    },
                }
            )
        elif method == "Storage.setCookies":
            emit({"id": msg_id, **reply_extra, "result": {}})
        elif method == "Target.closeTarget":
            tid = params["targetId"]
            existed = tab_meta.pop(tid, None) is not None
            if existed:
                csid = f"sess-{tid.split('-', 1)[1]}"
                emit(
                    {
                        "method": "Target.detachedFromTarget",
                        "params": {"sessionId": csid, "targetId": tid},
                    }
                )
                emit({"method": "Target.targetDestroyed", "params": {"targetId": tid}})
            emit({"id": msg_id, **reply_extra, "result": {"success": existed}})
        else:
            emit({"id": msg_id, **reply_extra, "result": {}})

    async def _run() -> None:
        loop_holder.append(asyncio.get_running_loop())
        server = CdpBridgeServer(send_to_extension=handle_ext, write_state=False)
        server_holder.append(server)
        ws_url = await server.start()
        pump_task = asyncio.create_task(pump_events())
        try:
            async with async_playwright() as pw:
                browser, context, pages = await connect_cdp_pages(
                    pw, ws_url, count=2, new_window=True, timeout_ms=10_000
                )
                assert len(pages) == 2
                assert len(context.pages) == 2
                cookies = await context.cookies()
                assert any(c["name"] == "SID" and c["domain"] == ".google.com" for c in cookies)
                assert state.get("get_cookies_calls", 0) >= 1
                for p in pages:
                    await p.close()
                await browser.close()
            await asyncio.sleep(0.05)
            assert state["disconnected"] is True
        finally:
            pump_task.cancel()
            await server.close()

    asyncio.run(_run())
