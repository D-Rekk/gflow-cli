"""Chrome Native Messaging stdio host process for the gflow CDP Bridge extension.

IMPORTANT: ``sys.stdout.buffer`` carries ONLY length-prefixed Native Messaging JSON frames.
All diagnostic logging MUST go to ``sys.stderr``.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import Any

from gflow_cli.cdp_bridge import (
    CdpBridgeServer,
    read_native_message,
    write_native_message,
)


def _log(msg: str) -> None:
    sys.stderr.write(f"[gflow-cdp-bridge-host] {msg}\n")
    sys.stderr.flush()


async def run_host() -> None:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    write_lock = threading.Lock()
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def send_to_extension(message: dict[str, Any]) -> None:
        try:
            with write_lock:
                write_native_message(stdout, message)
        except OSError:
            loop.call_soon_threadsafe(stop_event.set)

    server = CdpBridgeServer(send_to_extension=send_to_extension, write_state=True)
    ws_url = await server.start()
    _log(f"bridge listening on {ws_url}")

    def reader_thread() -> None:
        try:
            while True:
                msg = read_native_message(stdin)
                if msg is None:
                    break
                asyncio.run_coroutine_threadsafe(server.forward_from_extension(msg), loop)
        except Exception as exc:  # noqa: BLE001 — terminate cleanly on malformed/closed pipe
            _log(f"stdin reader stopped: {exc}")
        finally:
            loop.call_soon_threadsafe(stop_event.set)

    thread = threading.Thread(target=reader_thread, daemon=True)
    thread.start()
    try:
        await stop_event.wait()
    finally:
        await server.close()
        _log("bridge stopped")


def main() -> None:
    try:
        asyncio.run(run_host())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
