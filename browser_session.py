"""Persistent browser session management for Playwright.

Why a dedicated thread (important): uvicorn builds a **WindowsSelectorEventLoop**
whenever it runs with ``--reload`` or ``--workers > 1`` (``Config.use_subprocess``),
and a Selector loop cannot spawn subprocesses - asyncio's base class raises
``NotImplementedError``, which breaks Playwright's driver launch. The process-wide
event loop *policy* is untouched by uvicorn, so this module runs every Playwright
call on its own background thread with a loop it creates itself (``ProactorEventLoop``
on Windows, which fully supports subprocesses). Callers interact through a small
bridge: the lifecycle methods below plus :meth:`BrowserSession.run` for custom
automation tasks.

Usage::

    session = BrowserSession()
    if await session.ensure_authenticated():

        async def _task():                      # runs entirely on the browser loop
            page = await session.context.new_page()
            await page.goto("https://example.com")
            return await page.title()

        title = await session.run(_task)

All Playwright objects (context/pages) belong to the browser thread's loop, so
every await on them must happen inside a ``run()`` task - mixing them into the
caller's loop raises "Future attached to a different loop".

``./browser_profile`` (created on demand, gitignored) persists cookies/tokens
across restarts. Lifecycle is fail-soft: nothing starts until first use, and
``close()`` is a no-op when nothing was ever opened.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

from app.core.logging import get_logger

logger = get_logger(__name__)

# Default profile directory - already listed in .gitignore.
DEFAULT_PROFILE_DIR = Path("./browser_profile")

# Configurable via environment variables (all optional).
TARGET_URL = os.environ.get("MYAI_BROWSER_TARGET_URL", "http://127.0.0.1:8501")
LOGIN_TIMEOUT_SECONDS = float(os.environ.get("MYAI_BROWSER_LOGIN_TIMEOUT", "120"))
HEADED_FALLBACK_ENABLED = os.environ.get("MYAI_BROWSER_HEADED_FALLBACK", "true").lower() in (
    "true",
    "1",
    "yes",
)

# Selector that indicates the Streamlit console is authenticated (sidebar "Sign out").
AUTHENTICATED_SELECTOR = "text=Sign out"

_LAUNCH_ARGS = ["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"]
_VIEWPORT = {"width": 1920, "height": 1080}

_T = TypeVar("_T")


class BrowserSession:
    """Async session manager holding a persistent Playwright browser context.

    Safe for concurrent callers: loop/thread creation is guarded by a
    ``threading.Lock`` and all Playwright work is serialized on the single
    browser-loop thread (no ``SingletonLock`` collisions on ``./browser_profile``).
    """

    def __init__(self, profile_dir: Path | str = DEFAULT_PROFILE_DIR) -> None:
        self.profile_dir = Path(profile_dir)
        self._thread_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._playwright: Any | None = None
        self._browser_context: Any | None = None

    # ------------------------------------------------------------------ bridge
    @property
    def context(self) -> Any:
        """The persistent browser context - only touch it inside ``run()`` tasks."""
        return self._browser_context

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Start (once) the dedicated browser thread and its event loop."""
        with self._thread_lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            # Explicit Proactor on Windows: guarantees subprocess support no
            # matter what event-loop policy the host process runs under.
            loop: asyncio.AbstractEventLoop = (
                asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
            )
            ready = threading.Event()

            def _run() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(target=_run, name="browser-session", daemon=True)
            thread.start()
            if not ready.wait(timeout=10):
                raise RuntimeError("Browser session thread did not start within 10s.")
            self._loop, self._thread = loop, thread
            logger.info("browser_loop_started", loop_type=type(loop).__name__)
            return loop

    async def _call(self, coro: Awaitable[_T]) -> _T:
        """Await a browser-loop coroutine from any event loop."""
        loop = self._ensure_loop()
        if asyncio.get_running_loop() is loop:
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    async def run(self, task: Callable[[], Awaitable[_T]]) -> _T:
        """Run a full automation task on the browser loop and return its result.

        ``task`` is a zero-arg async callable; create it where convenient (a
        closure or ``lambda`` returning a coroutine) - it executes entirely on
        the browser thread's loop, which is the only place Playwright objects
        may be awaited.
        """
        return await self._call(task())

    # ------------------------------------------------------------- lifecycle
    async def initialize(self) -> None:
        """Start Playwright + the persistent context (idempotent; raises on failure)."""
        await self._call(self._initialize_impl())

    async def _launch_context(self, *, headless: bool) -> Any:
        assert self._playwright is not None, "playwright driver not started"
        return await self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(self.profile_dir),
            headless=headless,
            args=list(_LAUNCH_ARGS),
            viewport=dict(_VIEWPORT),
            locale="en-US",
            timezone_id="UTC",
        )

    async def _initialize_impl(self) -> None:
        if self._playwright is not None and self._browser_context is not None:
            return
        from playwright.async_api import async_playwright

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "browser_session_initializing",
            profile_dir=str(self.profile_dir.resolve()),
            target_url=TARGET_URL,
        )
        try:
            self._playwright = await async_playwright().start()
            self._browser_context = await self._launch_context(headless=True)
        except Exception as exc:
            # Roll back so the next attempt starts clean (no half-open driver).
            if self._browser_context is not None:
                with contextlib.suppress(Exception):
                    await self._browser_context.close()
                self._browser_context = None
            if self._playwright is not None:
                with contextlib.suppress(Exception):
                    await self._playwright.stop()
                self._playwright = None
            logger.error(
                "browser_session_init_failed",
                error=str(exc)[:300],
                exc_type=type(exc).__name__,
                exc_info=True,
            )
            raise
        logger.info(
            "browser_session_ready",
            context_id=id(self._browser_context),
            pages=len(self._browser_context.pages),
        )

    async def ensure_authenticated(self) -> bool:
        """Navigate to ``TARGET_URL``; if not logged in, fall back to a headed window.

        Headed fallback (when ``MYAI_BROWSER_HEADED_FALLBACK`` is enabled):
        relaunch ``headless=False``, wait up to ``MYAI_BROWSER_LOGIN_TIMEOUT``
        seconds for the authenticated selector (manual login or existing login
        logic), persist the profile, then relaunch headless for automated tasks.
        Never raises - returns ``False`` on any failure.
        """
        try:
            await self.initialize()
            return await self._call(self._ensure_authenticated_impl())
        except Exception as exc:
            logger.error(
                "browser_session_auth_check_failed",
                error=str(exc)[:300],
                exc_type=type(exc).__name__,
                exc_info=True,
            )
            return False

    async def _goto_and_check(self, page: Any) -> bool:
        await page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=30000)
        try:
            await page.wait_for_selector(AUTHENTICATED_SELECTOR, state="visible", timeout=5000)
            return True
        except Exception:
            return False

    async def _ensure_authenticated_impl(self) -> bool:
        assert self._browser_context is not None
        page = (
            self._browser_context.pages[0]
            if self._browser_context.pages
            else await self._browser_context.new_page()
        )
        if await self._goto_and_check(page):
            logger.info("browser_session_authenticated", url=TARGET_URL)
            return True

        if not HEADED_FALLBACK_ENABLED:
            logger.warning("browser_session_not_authenticated_headed_disabled", url=TARGET_URL)
            return False

        logger.info(
            "browser_session_headed_fallback",
            url=TARGET_URL,
            timeout_seconds=LOGIN_TIMEOUT_SECONDS,
        )
        # Relaunch headed so the user can log in manually.
        await self._browser_context.close()
        self._browser_context = await self._launch_context(headless=False)
        headed = (
            self._browser_context.pages[0]
            if self._browser_context.pages
            else await self._browser_context.new_page()
        )
        await headed.goto(TARGET_URL, wait_until="domcontentloaded", timeout=30000)
        try:
            await headed.wait_for_selector(
                AUTHENTICATED_SELECTOR,
                state="visible",
                timeout=int(LOGIN_TIMEOUT_SECONDS * 1000),
            )
            logger.info("browser_session_manual_login_complete", url=TARGET_URL)
        except Exception as exc:
            logger.warning(
                "browser_session_manual_login_timeout",
                url=TARGET_URL,
                timeout_seconds=LOGIN_TIMEOUT_SECONDS,
                error=str(exc)[:200],
            )
            return False

        # Persist cookies/storage to disk, then relaunch headless for task work.
        await self._browser_context.close()
        self._browser_context = await self._launch_context(headless=True)
        return True

    async def close(self) -> None:
        """Close the context + driver and stop the browser thread (flushes profile).

        No-op when nothing was ever started; safe to call multiple times.
        """
        with self._thread_lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None:
            return
        try:
            if loop.is_running():
                await asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(self._close_impl(), loop)
                )
        except Exception as exc:
            logger.warning(
                "browser_session_close_failed",
                error=str(exc)[:200],
                exc_type=type(exc).__name__,
                exc_info=True,
            )
        finally:
            if loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                with contextlib.suppress(Exception):
                    thread.join(timeout=10)
            with contextlib.suppress(Exception):
                loop.close()

    async def _close_impl(self) -> None:
        if self._browser_context is not None:
            ctx, self._browser_context = self._browser_context, None
            try:
                await ctx.close()
                logger.info("browser_context_closed")
            except Exception as exc:
                logger.warning("browser_context_close_failed", exc_type=type(exc).__name__, error=str(exc)[:200])
        if self._playwright is not None:
            pw, self._playwright = self._playwright, None
            try:
                await pw.stop()
                logger.info("playwright_stopped")
            except Exception as exc:
                logger.warning("playwright_stop_failed", exc_type=type(exc).__name__, error=str(exc)[:200])


# --------------------------------------------------------------------------- FastAPI wiring helpers
_session_instance: BrowserSession | None = None
_session_lock = threading.Lock()


def get_browser_session() -> BrowserSession:
    """Get or create the singleton BrowserSession instance (used by the FastAPI lifespan)."""
    global _session_instance
    with _session_lock:
        if _session_instance is None:
            _session_instance = BrowserSession()
        return _session_instance


async def shutdown_browser_session() -> None:
    """Shutdown hook: close the singleton if it was ever opened (never raises)."""
    global _session_instance
    with _session_lock:
        session, _session_instance = _session_instance, None
    if session is not None:
        with contextlib.suppress(Exception):
            await session.close()
