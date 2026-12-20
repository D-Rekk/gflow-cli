"""Native Messaging host and loopback WebSocket CDP relay for the gflow MV3 extension.

Provides zero-popup attachment to a running Chrome browser via Chrome's official
``chrome.debugger`` + Native Messaging APIs. Strictly loopback-only with a per-session
random URL token and strict owned-tab isolation handled by the extension.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
import shlex
import socket
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, cast
from urllib.parse import urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from gflow_cli.config import get_settings

NATIVE_HOST_NAME = "dev.gflow_cli.cdp_bridge"
DEFAULT_EXTENSION_ID = "fplggahinpbmfpcehgpmdpljocjlojhf"
BRIDGE_STATE_FILENAME = "cdp-bridge.json"
BRIDGE_LAUNCHER_FILENAME = "cdp-bridge-host.sh"
_MAX_NATIVE_MESSAGE_BYTES = 64 * 1024 * 1024
_EXTENSION_PATH = Path(__file__).resolve().parents[2] / "extensions" / "gflow-cdp-bridge"


def extension_dir() -> Path:
    """Return the unpacked MV3 extension directory bundled with this repo."""
    return _EXTENSION_PATH


def derive_extension_id(public_key_b64: str) -> str:
    """Compute Chrome's deterministic 32-char extension ID from a base64 DER public key."""
    raw = base64.b64decode(public_key_b64)
    digest = hashlib.sha256(raw).digest()[:16]
    return "".join(chr(ord("a") + (b >> 4)) + chr(ord("a") + (b & 0xF)) for b in digest)


def read_native_message(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one 4-byte LE length-prefixed JSON frame from Chrome Native Messaging stdin."""
    header = stream.read(4)
    if not header:
        return None
    if len(header) < 4:
        return None
    (length,) = struct.unpack("<I", header)
    if length == 0 or length > _MAX_NATIVE_MESSAGE_BYTES:
        raise ValueError(f"Invalid Native Messaging frame length: {length}")
    payload = stream.read(length)
    if len(payload) < length:
        return None
    data: Any = json.loads(payload.decode("utf-8"))
    return cast("dict[str, Any]", data) if isinstance(data, dict) else None


def write_native_message(stream: BinaryIO, message: dict[str, Any]) -> None:
    """Write one 4-byte LE length-prefixed JSON frame to Chrome Native Messaging stdout."""
    encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def bridge_state_path(home: Path | None = None) -> Path:
    base = home if home is not None else get_settings().home
    return base / BRIDGE_STATE_FILENAME


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _loopback_port_open(port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout_s):
            return True
    except OSError:
        return False


def read_live_bridge_endpoint(home: Path | None = None) -> str | None:
    """Return the active bridge ``ws://127.0.0.1:...`` URL if alive, else ``None``."""
    state_file = bridge_state_path(home)
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    mapping = cast("dict[str, Any]", data)
    pid = mapping.get("pid")
    port = mapping.get("port")
    ws_url = mapping.get("ws_url")
    if not (isinstance(pid, int) and isinstance(port, int) and isinstance(ws_url, str)):
        return None
    if not _pid_alive(pid) or not _loopback_port_open(port):
        return None
    return ws_url


def native_messaging_hosts_dir() -> Path:
    """Return Google Chrome's per-user ``NativeMessagingHosts`` directory."""
    home = Path.home()
    if sys.platform == "darwin":
        return (
            home / "Library" / "Application Support" / "Google" / "Chrome" / "NativeMessagingHosts"
        )
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        return local / "Google" / "Chrome" / "User Data" / "NativeMessagingHosts"
    config = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    return config / "google-chrome" / "NativeMessagingHosts"


def install_native_messaging_host(
    home: Path | None = None,
    *,
    extension_id: str | None = None,
    hosts_dir: Path | None = None,
) -> dict[str, Any]:
    """Install the executable launcher and Chrome Native Messaging host manifest."""
    base = home if home is not None else get_settings().home
    base.mkdir(parents=True, exist_ok=True)
    ext_id = (extension_id or DEFAULT_EXTENSION_ID).strip()
    launcher = base / BRIDGE_LAUNCHER_FILENAME
    python_bin = shlex.quote(sys.executable)
    home_env = shlex.quote(str(base))
    launcher.write_text(
        f"#!/bin/sh\nexport GFLOW_CLI_HOME={home_env}\n"
        f"exec {python_bin} -m gflow_cli.cdp_bridge_host \"$@\"\n",
        encoding="utf-8",
    )
    os.chmod(launcher, 0o700)

    target_hosts_dir = hosts_dir if hosts_dir is not None else native_messaging_hosts_dir()
    target_hosts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_hosts_dir / f"{NATIVE_HOST_NAME}.json"
    manifest = {
        "name": NATIVE_HOST_NAME,
        "description": "Native Messaging CDP relay for gflow-cli MV3 extension",
        "path": str(launcher),
        "type": "stdio",
        "allowed_origins": [f"chrome-extension://{ext_id}/"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "host_name": NATIVE_HOST_NAME,
        "extension_id": ext_id,
        "extension_dir": str(extension_dir()),
        "launcher_path": str(launcher),
        "manifest_path": str(manifest_path),
    }


def uninstall_native_messaging_host(
    home: Path | None = None,
    *,
    hosts_dir: Path | None = None,
) -> dict[str, Any]:
    """Remove the installed launcher, host manifest, and any stale state file."""
    base = home if home is not None else get_settings().home
    target_hosts_dir = hosts_dir if hosts_dir is not None else native_messaging_hosts_dir()
    removed: list[str] = []
    for path in (
        target_hosts_dir / f"{NATIVE_HOST_NAME}.json",
        base / BRIDGE_LAUNCHER_FILENAME,
        bridge_state_path(base),
    ):
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return {"removed": removed}


def bridge_status(
    home: Path | None = None,
    *,
    hosts_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect installation and live relay status for ``gflow cdp-bridge status``."""
    base = home if home is not None else get_settings().home
    target_hosts_dir = hosts_dir if hosts_dir is not None else native_messaging_hosts_dir()
    manifest_path = target_hosts_dir / f"{NATIVE_HOST_NAME}.json"
    launcher_path = base / BRIDGE_LAUNCHER_FILENAME
    ws_url = read_live_bridge_endpoint(base)
    return {
        "host_name": NATIVE_HOST_NAME,
        "extension_id": DEFAULT_EXTENSION_ID,
        "extension_dir": str(extension_dir()),
        "manifest_installed": manifest_path.is_file(),
        "manifest_path": str(manifest_path),
        "launcher_installed": launcher_path.is_file(),
        "launcher_path": str(launcher_path),
        "bridge_live": ws_url is not None,
        "ws_url": ws_url,
    }


class CdpBridgeServer:
    """Loopback WebSocket server bridging one Playwright client to the MV3 extension."""

    def __init__(
        self,
        send_to_extension: Any,
        *,
        home: Path | None = None,
        write_state: bool = True,
    ) -> None:
        self._send_to_extension = send_to_extension
        self._home = home
        self._write_state = write_state
        self.token = secrets.token_urlsafe(24)
        self.ws_path = f"/devtools/browser/{self.token}"
        self.port: int = 0
        self.ws_url: str = ""
        self._server: Server | None = None
        self._client: ServerConnection | None = None
        self._client_lock = asyncio.Lock()

    async def start(self) -> str:
        """Bind loopback port 0 and optionally publish ``cdp-bridge.json``."""
        server = await serve(
            self._handle_client,
            host="127.0.0.1",
            port=0,
            process_request=self._process_request,
            max_size=64 * 1024 * 1024,
        )
        self._server = server
        sock = server.sockets[0]
        self.port = int(sock.getsockname()[1])
        self.ws_url = f"ws://127.0.0.1:{self.port}{self.ws_path}"
        if self._write_state:
            _write_json_atomic(
                bridge_state_path(self._home),
                {
                    "pid": os.getpid(),
                    "port": self.port,
                    "ws_url": self.ws_url,
                    "token": self.token,
                    "extension_id": DEFAULT_EXTENSION_ID,
                },
            )
        return self.ws_url

    async def close(self) -> None:
        """Stop the WebSocket server and remove the state file."""
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:  # noqa: BLE001, S110
                pass
            self._client = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._write_state:
            state_file = bridge_state_path(self._home)
            try:
                if state_file.exists():
                    state_file.unlink()
            except OSError:
                pass

    def _http_json(self, payload: dict[str, Any]) -> Response:
        body = json.dumps(payload).encode("utf-8")
        headers = Headers(
            [("Content-Type", "application/json"), ("Content-Length", str(len(body)))]
        )
        return Response(200, "OK", headers, body)

    def _http_error(self, status: int, reason: str) -> Response:
        body = reason.encode("utf-8")
        headers = Headers([("Content-Type", "text/plain"), ("Content-Length", str(len(body)))])
        return Response(status, reason, headers, body)

    async def _process_request(self, _conn: ServerConnection, request: Request) -> Response | None:
        path = urlsplit(request.path).path
        if path in (f"/json/version/{self.token}", "/json/version"):
            return self._http_json(
                {
                    "Browser": "Chrome/gflow-cdp-bridge",
                    "Protocol-Version": "1.3",
                    "webSocketDebuggerUrl": self.ws_url,
                }
            )
        if path == self.ws_path:
            return None
        if path.startswith("/devtools/browser/"):
            return self._http_error(403, "Forbidden")
        return self._http_error(404, "Not Found")

    async def forward_from_extension(self, message: dict[str, Any]) -> None:
        """Forward a JSON reply or CDP event from the extension to the active client."""
        if message.get("type") == "pong":
            return
        client = self._client
        if client is None:
            return
        try:
            await client.send(json.dumps(message, separators=(",", ":")))
        except ConnectionClosed:
            pass

    async def _handle_client(self, websocket: ServerConnection) -> None:
        if self._client_lock.locked():
            await websocket.close(code=1013, reason="Another gflow CDP client is already attached")
            return
        async with self._client_lock:
            self._client = websocket
            try:
                async for raw in websocket:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        self._send_to_extension(data)
            except ConnectionClosed:
                pass
            finally:
                if self._client is websocket:
                    self._client = None
                self._send_to_extension({"type": "client_disconnected"})
