"""Headless-first Chrome launch helpers, lean Chromium flags, and optional static-asset blocking.

Strictly ToS-compliant: this module only configures standard Chromium runtime flags
(new headless mode, disabling background update/sync noise, keeping background tabs
active while waiting on Flow responses) and optional blocking of non-essential static
assets (fonts, media previews, third-party analytics). It never performs CAPTCHA/reCAPTCHA
solving, anti-bot bypasses, or fingerprint spoofing.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import click
import structlog

from gflow_cli.browser_manager import chrome_strategy_requested, launch_browser_identity
from gflow_cli.config import reset_settings
from gflow_cli.errors import ConfigurationError

if TYPE_CHECKING:
    from pathlib import Path

    from playwright.async_api import BrowserContext, Page

log = structlog.get_logger(__name__)

HeadlessMode = Literal["chrome", "chromium_headless_shell"]

#: Lean, ToS-compliant Chromium launch flags for headless / multi-tab runs.
#: Cuts background noise and prevents Chrome from throttling background tab timers
#: while parallel tabs wait on Flow generation responses.
LEAN_CHROMIUM_ARGS: tuple[str, ...] = (
    "--disable-background-networking",
    "--disable-sync",
    "--disable-default-apps",
    "--disable-extensions",
    "--disable-component-update",
    "--no-first-run",
    "--metrics-recording-only",
    "--mute-audio",
    "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
)

#: Resource types safe to block when optional lightweight static-asset blocking is enabled.
#: Never includes document, script, stylesheet, xhr, fetch, or image (Flow grid/composer
#: relies on stylesheets, scripts, API traffic, and tile metadata).
_BLOCKED_RESOURCE_TYPES: frozenset[str] = frozenset({"font", "media"})

#: Third-party analytics/telemetry host suffixes safe to block.
_BLOCKED_ANALYTICS_HOSTS: tuple[str, ...] = (
    "google-analytics.com",
    "analytics.google.com",
    "googletagmanager.com",
    "doubleclick.net",
)

#: Flow, Google Auth, CDN, and reCAPTCHA hosts that must never be blocked.
_PROTECTED_HOST_SUFFIXES: tuple[str, ...] = (
    "flow.google.com",
    "labs.google",
    "aisandbox-pa.googleapis.com",
    "flow-content.google",
    "lh3.googleusercontent.com",
    "lh3.google.com",
    "storage.googleapis.com",
    "accounts.google.com",
)

#: Font URL substrings required for Angular Material <mat-icon> ligatures in Flow's UI.
#: Blocking these expands 24px icons into wide English text ("arrow_forward") and can
#: break layout/hit-testing in pre-submit button gates.
_REQUIRED_ICON_FONT_TOKENS: tuple[str, ...] = ("materialsymbols", "materialicons")


def resolve_headless_identity(
    profile_dir: Path,
    *,
    headless: bool,
    headless_mode: HeadlessMode = "chrome",
) -> dict[str, str | None]:
    """Resolve Playwright ``channel`` / ``executable_path`` respecting ``headless_mode``.

    * ``"chrome"`` (default): delegates to :func:`launch_browser_identity` so Chrome-marked
      profiles (e.g. ``profile_ultra``) launch real Google Chrome via ``channel="chrome"``
      and ``CHROME_BINARY`` continues to work unchanged.
    * ``"chromium_headless_shell"``: opt-in mode for a separate internal-Chromium profile
      running headless. Refuses a Chrome-marked profile loudly to prevent cookie-decryption
      failures or Chromium downgrade cleanup (#222, #477).
    """
    if headless and headless_mode == "chromium_headless_shell":
        if chrome_strategy_requested(profile_dir):
            raise ConfigurationError(
                detail=(
                    f"Profile {profile_dir} uses the 'chrome' browser strategy, which is "
                    "incompatible with headless_mode='chromium_headless_shell'."
                ),
                remediation_hint=(
                    "Use headless_mode='chrome' for this profile, or create a separate "
                    "internal-Chromium profile with `gflow auth login --browser chromium`."
                ),
            )
        return {"channel": None}
    return launch_browser_identity(profile_dir)


def extra_launch_args(
    *,
    headless: bool,
    headless_mode: HeadlessMode = "chrome",
    lean_browser: bool = False,
    channel: str | None = None,
    executable_path: str | None = None,
) -> list[str]:
    """Optional extra Chromium flags for headless-first / lean multi-tab launches.

    Returns ``[]`` when ``lean_browser`` is False so default single-tab launch kwargs
    stay byte-identical to upstream.
    """
    if not lean_browser:
        return []
    args: list[str] = []
    if headless and headless_mode == "chrome" and (channel == "chrome" or executable_path):
        args.append("--headless=new")
    args.extend(LEAN_CHROMIUM_ARGS)
    return args


def _host_matches(host: str, suffix: str) -> bool:
    return host == suffix or host.endswith(f".{suffix}")


def should_block_static_request(url: str, resource_type: str) -> bool:
    """Return True when a request is non-essential static noise safe to abort.

    Protects all Flow API, auth, CDN, and reCAPTCHA traffic. Blocks web fonts,
    audio/video media previews, and third-party analytics beacons.
    """
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if "recaptcha" in parsed.path.lower() and (
        _host_matches(host, "google.com") or _host_matches(host, "gstatic.com")
    ):
        return False
    if any(_host_matches(host, blocked) for blocked in _BLOCKED_ANALYTICS_HOSTS):
        return True
    if resource_type not in _BLOCKED_RESOURCE_TYPES:
        return False
    if resource_type == "font":
        compact = "".join(ch for ch in f"{parsed.path}{parsed.query}".lower() if ch.isalnum())
        if any(token in compact for token in _REQUIRED_ICON_FONT_TOKENS):
            return False
    return not any(_host_matches(host, protected) for protected in _PROTECTED_HOST_SUFFIXES)


async def install_static_asset_blocker(
    context: BrowserContext,
) -> Callable[[], Awaitable[None]]:
    """Attach a lightweight static-asset route blocker to ``context``; return unroute callback."""

    async def _route_handler(route: Any) -> None:
        request = route.request
        url = str(getattr(request, "url", ""))
        rtype = str(getattr(request, "resource_type", ""))
        if should_block_static_request(url, rtype):
            await route.abort()
            return
        await route.fallback()

    await context.route("**/*", _route_handler)
    log.info("browser.static_asset_blocker_installed")

    async def _uninstall() -> None:
        await context.unroute("**/*", _route_handler)

    return _uninstall


async def install_static_asset_blocker_on_page(
    page: Page,
) -> Callable[[], Awaitable[None]]:
    """Attach the static-asset route blocker to a single ``page`` (used for CDP attach)."""

    async def _route_handler(route: Any) -> None:
        request = route.request
        url = str(getattr(request, "url", ""))
        rtype = str(getattr(request, "resource_type", ""))
        if should_block_static_request(url, rtype):
            await route.abort()
            return
        await route.fallback()

    await page.route("**/*", _route_handler)
    log.info("browser.static_asset_blocker_installed_on_page")

    async def _uninstall() -> None:
        await page.unroute("**/*", _route_handler)

    return _uninstall


def _apply_headless_mode(
    _ctx: click.Context, _param: click.Parameter, value: str | None
) -> None:
    if value is None:
        return
    os.environ["GFLOW_CLI_HEADLESS_MODE"] = value
    reset_settings()


def _apply_block_static_assets(
    _ctx: click.Context, _param: click.Parameter, value: bool | None
) -> None:
    if value is None:
        return
    os.environ["GFLOW_CLI_BLOCK_STATIC_ASSETS"] = "1" if value else "0"
    reset_settings()


def headless_launch_options() -> Callable[[Any], Any]:
    """Decorator adding ``--headless-mode`` and ``--block-static-assets`` CLI flags."""

    def decorator(func: Any) -> Any:
        func = click.option(
            "--block-static-assets/--no-block-static-assets",
            default=None,
            expose_value=False,
            callback=_apply_block_static_assets,
            help=(
                "Block non-essential static assets (fonts, media previews, third-party "
                "analytics) to lower per-tab memory/network overhead. Overrides "
                "GFLOW_CLI_BLOCK_STATIC_ASSETS."
            ),
        )(func)
        return click.option(
            "--headless-mode",
            type=click.Choice(["chrome", "chromium_headless_shell"]),
            default=None,
            expose_value=False,
            callback=_apply_headless_mode,
            help=(
                "Headless browser binary mode: 'chrome' (default; full Google Chrome "
                "with --headless=new) or 'chromium_headless_shell' (opt-in lightweight "
                "shell for an internal-Chromium profile). Overrides GFLOW_CLI_HEADLESS_MODE."
            ),
        )(func)

    return decorator
