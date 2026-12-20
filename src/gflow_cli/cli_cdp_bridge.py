"""CLI commands for installing and inspecting the zero-popup gflow CDP Bridge extension."""

from __future__ import annotations

import click

from gflow_cli import json_output
from gflow_cli.cdp_bridge import (
    DEFAULT_EXTENSION_ID,
    bridge_status,
    install_native_messaging_host,
    uninstall_native_messaging_host,
)


@click.group("cdp-bridge")
def cdp_bridge() -> None:
    """Manage the zero-popup MV3 Chrome extension bridge (chrome.debugger + Native Messaging)."""


@cdp_bridge.command("install")
@click.option(
    "--extension-id",
    default=DEFAULT_EXTENSION_ID,
    show_default=True,
    help="Chrome extension ID allowed to connect to the Native Messaging host.",
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON output.")
def install_cmd(extension_id: str, as_json: bool) -> None:
    """Install the Native Messaging host manifest and launcher for Chrome."""
    result = install_native_messaging_host(extension_id=extension_id)
    if as_json:
        json_output.emit(result)
        return
    click.echo(f"Installed Native Messaging host: {result['host_name']}")
    click.echo(f"  Manifest:  {result['manifest_path']}")
    click.echo(f"  Launcher:  {result['launcher_path']}")
    click.echo(f"  Extension: {result['extension_id']}")
    click.echo("\nLoad unpacked in Chrome (chrome://extensions -> Developer mode):")
    click.echo(f"  {result['extension_dir']}")


@cdp_bridge.command("status")
@click.option("--json", "as_json", is_flag=True, help="Print JSON output.")
def status_cmd(as_json: bool) -> None:
    """Check whether the host manifest is installed and the extension bridge is live."""
    info = bridge_status()
    if as_json:
        json_output.emit(info)
        return
    click.echo(f"Host name:          {info['host_name']}")
    click.echo(f"Extension ID:       {info['extension_id']}")
    click.echo(f"Extension dir:      {info['extension_dir']}")
    click.echo(f"Manifest installed: {info['manifest_installed']} ({info['manifest_path']})")
    click.echo(f"Launcher installed: {info['launcher_installed']} ({info['launcher_path']})")
    click.echo(f"Bridge live:        {info['bridge_live']}")
    if info["ws_url"]:
        click.echo(f"Endpoint:           {info['ws_url']}")


@cdp_bridge.command("uninstall")
@click.option("--json", "as_json", is_flag=True, help="Print JSON output.")
def uninstall_cmd(as_json: bool) -> None:
    """Remove the Native Messaging host manifest, launcher, and stale bridge state."""
    result = uninstall_native_messaging_host()
    if as_json:
        json_output.emit(result)
        return
    if not result["removed"]:
        click.echo("Nothing to remove.")
        return
    click.echo("Removed:")
    for path in result["removed"]:
        click.echo(f"  {path}")
