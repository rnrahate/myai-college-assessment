"""BrowserSession must run Playwright work on a subprocess-capable loop.

uvicorn builds a WindowsSelectorEventLoop whenever it runs with ``--reload`` or
``--workers > 1`` (``Config.use_subprocess``), and a Selector loop cannot spawn
subprocesses - Playwright's driver launch raised ``NotImplementedError`` from
asyncio's base loop. The session therefore owns a dedicated thread + loop; this
test proves a subprocess exec works there even when the host loop is a Selector
(the exact ``uvicorn --reload`` condition). No Chromium required.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from browser_session import BrowserSession


def test_browser_loop_spawns_subprocesses_even_on_selector_host(tmp_path: Path) -> None:
    session = BrowserSession(profile_dir=tmp_path)

    async def echo() -> str:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "print('x')",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await proc.communicate()
        return out.decode().strip()

    async def scenario() -> str:
        browser_loop = session._ensure_loop()
        if sys.platform == "win32":
            # A subprocess-capable loop on Windows is a Proactor; uvicorn's
            # --reload Selector loop could never do this.
            assert type(browser_loop).__name__ == "ProactorEventLoop"
        result = await asyncio.wait_for(
            asyncio.wrap_future(asyncio.run_coroutine_threadsafe(echo(), browser_loop)),
            timeout=30,
        )
        await session.close()  # no-op for playwright; stops + joins the thread
        return result

    host = asyncio.SelectorEventLoop()  # mirror `uvicorn --reload` on Windows
    try:
        result = host.run_until_complete(scenario())
    finally:
        host.close()
    assert result == "x"


def test_close_is_idempotent_without_init(tmp_path: Path) -> None:
    async def scenario() -> None:
        session = BrowserSession(profile_dir=tmp_path)
        await session.close()  # never opened -> no-op, no thread
        await session.close()

    asyncio.run(scenario())
