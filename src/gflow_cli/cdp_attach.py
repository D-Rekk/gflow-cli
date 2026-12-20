"""Safe, isolated CDP attach mode for reusing an already-running local Chrome browser.

Connects only to loopback endpoints (either Chrome's ``DevToolsActivePort`` file or an
explicit loopback ``http(s)``/``ws(s)`` URL). Opens gflow's owned tabs in a dedicated
separate Chrome window and closes ONLY those owned tabs on exit — never closing the
user's own Chrome windows, tabs, or browser process.
"""

from __future__ import annotations

import os
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import click
import structlog

from gflow_cli.cdp_bridge import extension_dir, read_live_bridge_endpoint
from gflow_cli.config import reset_settings
from gflow_cli.errors import ConfigurationError

if TYPE_CHECKING:
    from playwright.async_api import Browser, BrowserContext, Page

log = structlog.get_logger(__name__)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_URL_SCHEMES: frozenset[str] = frozenset({"http", "https", "ws", "wss"})
_REMOTE_DEBUG_HINT = (
    "Install the zero-popup gflow CDP Bridge extension (`gflow cdp-bridge install`, then load "
    f"{extension_dir()} in chrome://extensions), or enable remote debugging in "
    "chrome://inspect/#remote-debugging and retry with --cdp auto."
)
_BRIDGE_OFFLINE_HINT = (
    "Run `gflow cdp-bridge install`, load unpacked extension "
    f"{extension_dir()} in Chrome (chrome://extensions -> Developer mode), and check "
    "`gflow cdp-bridge status`."
)


def _empty_pages() -> list[Page]:
    return []


@dataclass
class CdpClientState:
    """Out-of-band CDP attachment state per client (keeps FlowApiClient.__dict__ unchanged)."""

    browser: Any = None
    owned_pages: list[Page] = field(default_factory=_empty_pages)


_CDP_STATES: weakref.WeakKeyDictionary[Any, CdpClientState] = weakref.WeakKeyDictionary()


def set_cdp_state(client: Any, browser: Any, owned_pages: list[Page]) -> None:
    """Record active CDP attachment state for ``client``."""
    _CDP_STATES[client] = CdpClientState(browser=browser, owned_pages=list(owned_pages))


def get_cdp_state(client: Any) -> CdpClientState | None:
    """Return active CDP attachment state for ``client``, or ``None``."""
    return _CDP_STATES.get(client)


def pop_cdp_state(client: Any) -> CdpClientState | None:
    """Remove and return active CDP attachment state for ``client``."""
    return _CDP_STATES.pop(client, None)


def default_devtools_port_files() -> list[Path]:
    """Return standard OS locations of Chrome's ``DevToolsActivePort`` file."""
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support"
        return [
            base / "Google" / "Chrome" / "DevToolsActivePort",
            base / "Google" / "Chrome Beta" / "DevToolsActivePort",
            base / "Google" / "Chrome Canary" / "DevToolsActivePort",
            base / "Chromium" / "DevToolsActivePort",
        ]
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        return [
            local / "Google" / "Chrome" / "User Data" / "DevToolsActivePort",
            local / "Google" / "Chrome Beta" / "User Data" / "DevToolsActivePort",
            local / "Google" / "Chrome SxS" / "User Data" / "DevToolsActivePort",
            local / "Chromium" / "User Data" / "DevToolsActivePort",
        ]
    config = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    return [
        config / "google-chrome" / "DevToolsActivePort",
        config / "google-chrome-beta" / "DevToolsActivePort",
        config / "chromium" / "DevToolsActivePort",
    ]


def _parse_devtools_port_file(port_file: Path) -> str:
    """Parse ``port`` + ``ws_path`` from Chrome's ``DevToolsActivePort`` file."""
    try:
        lines = [line.strip() for line in port_file.read_text(encoding="utf-8").splitlines()]
    except OSError as exc:
        raise ConfigurationError(
            detail=f"Could not read DevToolsActivePort file {port_file}: {exc}",
            remediation_hint=_REMOTE_DEBUG_HINT,
        ) from exc
    non_empty = [line for line in lines if line]
    if len(non_empty) < 2:
        raise ConfigurationError(
            detail=(
                f"DevToolsActivePort file {port_file} is incomplete "
                f"(expected port and WebSocket path lines)."
            ),
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    port_raw, ws_path = non_empty[0], non_empty[1]
    if not port_raw.isdigit():
        raise ConfigurationError(
            detail=f"DevToolsActivePort file {port_file} has invalid port {port_raw!r}.",
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    port = int(port_raw)
    if not (1 <= port <= 65535):
        raise ConfigurationError(
            detail=f"DevToolsActivePort file {port_file} port out of range: {port}.",
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    if not ws_path.startswith("/"):
        ws_path = f"/{ws_path}"
    return f"ws://127.0.0.1:{port}{ws_path}"


def _validate_loopback_cdp_url(url: str) -> str:
    """Validate that an explicit CDP URL uses an allowed scheme and loopback host."""
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise ConfigurationError(
            detail=f"Invalid --cdp URL {url!r}: {exc}",
            remediation_hint=_REMOTE_DEBUG_HINT,
        ) from exc
    scheme = parsed.scheme.lower()
    if scheme not in _URL_SCHEMES:
        raise ConfigurationError(
            detail=(
                f"Unsupported --cdp scheme {parsed.scheme!r} in {url!r}. "
                f"Expected one of: {sorted(_URL_SCHEMES)!r}."
            ),
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise ConfigurationError(
            detail=(
                f"Refusing non-loopback --cdp host {host!r}. "
                "CDP attach only connects to localhost / 127.0.0.1 / ::1."
            ),
            remediation_hint="Point --cdp at a local Chrome instance on 127.0.0.1 or use 'auto'.",
        )
    return url


def resolve_cdp_endpoint(cdp_spec: str) -> str:
    """Resolve ``--cdp`` (``'bridge'``, ``'auto'``, ``DevToolsActivePort`` path, or URL)."""
    spec = cdp_spec.strip()
    if not spec:
        raise ConfigurationError(
            detail="--cdp value cannot be empty.",
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    low = spec.lower()
    if low == "bridge":
        live = read_live_bridge_endpoint()
        if live is not None:
            return live
        raise ConfigurationError(
            detail="gflow CDP Bridge extension is not connected.",
            remediation_hint=_BRIDGE_OFFLINE_HINT,
        )
    if low == "auto":
        live = read_live_bridge_endpoint()
        if live is not None:
            log.info("cdp.using_extension_bridge")
            return live
        for candidate in default_devtools_port_files():
            if candidate.is_file():
                return _parse_devtools_port_file(candidate)
        checked = ", ".join(str(p) for p in default_devtools_port_files())
        raise ConfigurationError(
            detail=(
                "gflow CDP Bridge extension is offline and no Chrome DevToolsActivePort file "
                f"was found (checked: {checked})."
            ),
            remediation_hint=_REMOTE_DEBUG_HINT,
        )
    if "://" in spec:
        return _validate_loopback_cdp_url(spec)
    path = Path(spec).expanduser()
    if path.is_file():
        return _parse_devtools_port_file(path)
    raise ConfigurationError(
        detail=(
            f"Invalid --cdp value {spec!r}: expected 'bridge', 'auto', an existing "
            "DevToolsActivePort file, or a loopback http(s)/ws(s) URL."
        ),
        remediation_hint=_REMOTE_DEBUG_HINT,
    )


async def _create_pages_in_new_window(
    browser: Any,
    context: Any,
    *,
    count: int,
) -> list[Page]:
    """Open ``count`` tabs inside one dedicated separate Chrome window via CDP."""
    cdp = await browser.new_browser_cdp_session()
    pages: list[Page] = []
    try:
        async with context.expect_page() as page_info:
            await cdp.send(
                "Target.createTarget",
                {"url": "about:blank", "newWindow": True},
            )
        first = await page_info.value
        pages.append(first)
        # Bring the new window forward once so subsequent targets attach to the same window.
        try:
            await first.bring_to_front()
        except Exception:  # noqa: BLE001 — non-fatal on headless/minimized window managers
            log.debug("cdp.bring_to_front_skipped", exc_info=True)
        for _ in range(count - 1):
            async with context.expect_page() as next_info:
                await cdp.send(
                    "Target.createTarget",
                    {"url": "about:blank", "newWindow": False, "background": True},
                )
            pages.append(await next_info.value)
    except Exception:
        for page in pages:
            try:
                await page.close()
            except Exception:  # noqa: BLE001, S110
                pass
        raise
    finally:
        try:
            await cdp.detach()
        except Exception:  # noqa: BLE001, S110
            pass
    return pages


async def _open_fallback_pages(context: Any, count: int) -> list[Page]:
    """Open ``count`` tabs directly on ``context``, closing partial tabs on failure."""
    owned: list[Page] = []
    try:
        for _ in range(count):
            owned.append(await context.new_page())
    except Exception:
        for page in owned:
            try:
                await page.close()
            except Exception:  # noqa: BLE001, S110
                pass
        raise
    return owned


async def connect_cdp_pages(
    pw: Any,
    cdp_url: str,
    *,
    count: int,
    new_window: bool = True,
    timeout_ms: float = 60_000,
) -> tuple[Browser, BrowserContext, list[Page]]:
    """Connect to a running Chrome via CDP and open ``count`` owned ``Page`` tabs.

    Pre-existing user tabs and windows are never added to ``owned_pages`` and never modified.
    """
    n = max(1, count)
    try:
        browser = await pw.chromium.connect_over_cdp(cdp_url, timeout=timeout_ms)
    except Exception as exc:
        raise ConfigurationError(
            detail=f"Could not connect to Chrome CDP at {cdp_url}: {exc}",
            remediation_hint=_REMOTE_DEBUG_HINT,
        ) from exc
    try:
        contexts = list(getattr(browser, "contexts", ()))
        if not contexts:
            raise ConfigurationError(
                detail="CDP-attached Chrome exposed no default browser context.",
                remediation_hint="Ensure a Chrome window is open and retry.",
            )
        context = contexts[0]
        owned_pages: list[Page] = []
        if new_window and hasattr(browser, "new_browser_cdp_session"):
            try:
                owned_pages = await _create_pages_in_new_window(browser, context, count=n)
            except Exception as exc:  # noqa: BLE001 — fall back if Target.createTarget unsupported
                log.warning(
                    "cdp.new_window_fallback",
                    error_class=type(exc).__name__,
                    detail=str(exc),
                )
        if not owned_pages:
            owned_pages = await _open_fallback_pages(context, n)
        log.info(
            "cdp.attached",
            owned_tabs=len(owned_pages),
            new_window=new_window,
            existing_tabs=max(0, len(getattr(context, "pages", ())) - len(owned_pages)),
        )
        return browser, context, owned_pages
    except BaseException:
        try:
            await browser.close()
        except Exception:  # noqa: BLE001, S110
            pass
        raise


async def close_cdp_resources(owned_pages: list[Page], browser: Browser | None) -> None:
    """Close ONLY ``owned_pages`` and disconnect ``browser`` without closing Chrome."""
    for page in owned_pages:
        try:
            await page.close()
        except Exception:  # noqa: BLE001, S110 — tab may already have been closed by user
            pass
    if browser is not None:
        try:
            await browser.close()
        except Exception:  # noqa: BLE001
            log.warning("cdp.disconnect_failed", exc_info=True)


def _apply_cdp_url(_ctx: click.Context, _param: click.Parameter, value: str | None) -> None:
    if value is None:
        return
    os.environ["GFLOW_CLI_CDP_URL"] = value
    reset_settings()


def _apply_cdp_new_window(
    _ctx: click.Context, _param: click.Parameter, value: bool | None
) -> None:
    if value is None:
        return
    os.environ["GFLOW_CLI_CDP_NEW_WINDOW"] = "1" if value else "0"
    reset_settings()


def cdp_options() -> Callable[[Any], Any]:
    """Decorator adding ``--cdp`` and ``--cdp-new-window`` CLI flags."""

    def decorator(func: Any) -> Any:
        func = click.option(
            "--cdp-new-window/--no-cdp-new-window",
            default=None,
            expose_value=False,
            callback=_apply_cdp_new_window,
            help=(
                "When using --cdp, open gflow tabs in a dedicated separate Chrome window "
                "(default: on). Overrides GFLOW_CLI_CDP_NEW_WINDOW."
            ),
        )(func)
        return click.option(
            "--cdp",
            "cdp_url",
            default=None,
            expose_value=False,
            callback=_apply_cdp_url,
            help=(
                "Attach to an already-running local Chrome over CDP instead of launching "
                "a separate profile. Pass 'auto' (prefers the zero-popup MV3 extension "
                "bridge, falls back to DevToolsActivePort), 'bridge', a file path, or a "
                "loopback http(s)/ws(s) URL. Overrides GFLOW_CLI_CDP_URL."
            ),
        )(func)

    return decorator
