"""Persistent browser session management for Playwright.

Provides a reusable async session manager that keeps a Chromium profile on disk
(``./browser_profile``) so login state persists across application restarts.
Implements lazy initialization, headed fallback for manual login, and a global
async lock to prevent ``SingletonLock`` collisions when concurrent tasks request
the same profile directory.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default profile directory - add to .gitignore
DEFAULT_PROFILE_DIR = Path("./browser_profile")

# Configurable via environment variables (see config.py)
TARGET_URL = os.environ.get("MYAI_BROWSER_TARGET_URL", "http://127.0.0.1:8501")
LOGIN_TIMEOUT_SECONDS = float(os.environ.get("MYAI_BROWSER_LOGIN_TIMEOUT", "120"))
HEADED_FALLBACK_ENABLED = os.environ.get("MYAI_BROWSER_HEADED_FALLBACK", "true").lower() in ("true", "1", "yes")

# Selector that indicates the Streamlit console is authenticated (sidebar Sign out button present)
AUTHENTICATED_SELECTOR = "text=Sign out"


class BrowserSession:
    """Async session manager holding a persistent Playwright browser context.

    Usage:
        session = BrowserSession(profile_dir=Path("./browser_profile"))
        async with session:
            if await session.ensure_authenticated():
                page = await session.context.new_page()
                # ... automate tasks ...
    """

    def __init__(self, profile_dir: Path | str = DEFAULT_PROFILE_DIR) -> None:
        self.profile_dir = Path(profile_dir)
        self._lock = asyncio.Lock()
        self._playwright: Any | None = None
        self._browser_context: Any | None = None
        self._is_initialized = False

    async def __aenter__(self) -> BrowserSession:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Launch persistent context with lock protection (thread-safe via asyncio.Lock)."""
        async with self._lock:
            if self._is_initialized and self._browser_context is not None:
                return

            try:
                from playwright.async_api import async_playwright

                self.profile_dir.mkdir(parents=True, exist_ok=True)

                logger.info("browser_session_initializing", extra={
                    "profile_dir": str(self.profile_dir.resolve()),
                    "target_url": TARGET_URL,
                })

                self._playwright = await async_playwright().start()
                self._browser_context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    headless=True,  # default headless; ensure_authenticated may relaunch headed
                    args=[
                        "--disable-dev-shm-usage",
                        "--no-sandbox",  # required in many CI/containers
                        "--disable-gpu",
                    ],
                    viewport={"width": 1920, "height": 1080},
                    locale="en-US",
                    timezone_id="UTC",
                )

                self._is_initialized = True
                logger.info("browser_session_ready", extra={
                    "context_id": id(self._browser_context),
                    "pages_count": len(self._browser_context.pages),
                })

            except Exception as exc:
                logger.error("browser_session_init_failed", exc_info=True, extra={
                    "profile_dir": str(self.profile_dir),
                    "error": str(exc),
                })
                # Cleanup partial state
                await self.close()
                raise RuntimeError(
                    f"Failed to initialize persistent browser context at {self.profile_dir}: {exc}"
                ) from exc

    async def ensure_authenticated(self) -> bool:
        """Navigate to TARGET_URL and check if logged in.

        If not authenticated, relaunch headless=False (headed mode) so the user
        can manually log in (or existing login logic runs), wait for the
        authenticated selector, then save the profile and continue headless.
        """
        if not self._is_initialized or self._browser_context is None:
            await self.initialize()

        assert self._browser_context is not None

        try:
            page = self._browser_context.pages[0] if self._browser_context.pages else await self._browser_context.new_page()
            await page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=30000)

            # Check for authenticated indicator
            try:
                await page.wait_for_selector(AUTHENTICATED_SELECTOR, state="visible", timeout=5000)
                logger.info("browser_session_authenticated", extra={"url": TARGET_URL})
                return True
            except Exception:
                pass

            # Not authenticated - headed fallback
            if not HEADED_FALLBACK_ENABLED:
                logger.warning("browser_session_not_authenticated_headed_disabled", extra={"url": TARGET_URL})
                return False

            logger.info("browser_session_headed_fallback", extra={
                "url": TARGET_URL,
                "timeout": LOGIN_TIMEOUT_SECONDS,
            })

            # Close current context and relaunch headed
            await self._browser_context.close()
            self._browser_context = None
            self._is_initialized = False

            async with self._lock:
                self._browser_context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    headless=False,  # headed for manual login
                    args=[
                        "--disable-dev-shm-usage",
                        "--no-sandbox",
                        "--disable-gpu",
                    ],
                    viewport={"width": 1920, "height": 1080},
                    locale="en-US",
                    timezone_id="UTC",
                )

            headed_page = self._browser_context.pages[0] if self._browser_context.pages else await self._browser_context.new_page()
            await headed_page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=30000)

            # Wait for authenticated selector with generous timeout (manual login window)
            try:
                await headed_page.wait_for_selector(
                    AUTHENTICATED_SELECTOR,
                    state="visible",
                    timeout=int(LOGIN_TIMEOUT_SECONDS * 1000),
                )
                logger.info("browser_session_manual_login_complete", extra={"url": TARGET_URL})
            except Exception as exc:
                logger.warning("browser_session_manual_login_timeout", extra={
                    "url": TARGET_URL,
                    "timeout_seconds": LOGIN_TIMEOUT_SECONDS,
                    "error": str(exc),
                })
                return False

            # Save profile state by closing cleanly (persists cookies/storage to disk)
            await self._browser_context.close()
            self._browser_context = None
            self._is_initialized = False

            # Relaunch headless for subsequent automated tasks
            await self.initialize()
            return True

        except Exception as exc:
            logger.error("browser_session_auth_check_failed", exc_info=True, extra={
                "url": TARGET_URL,
                "error": str(exc),
            })
            return False

    async def close(self) -> None:
        """Gracefully close browser context and stop Playwright (flushes profile to disk)."""
        async with self._lock:
            try:
                if self._browser_context is not None:
                    await self._browser_context.close()
                    logger.info("browser_context_closed", extra={"context_id": id(self._browser_context)})
                    self._browser_context = None

                if self._playwright is not None:
                    await self._playwright.stop()
                    logger.info("playwright_stopped")
                    self._playwright = None

                self._is_initialized = False

            except Exception as exc:
                logger.error("browser_session_close_failed", exc_info=True, extra={"error": str(exc)})


# --------------------------------------------------------------------------- FastAPI wiring helpers

_session_instance: BrowserSession | None = None


def get_browser_session() -> BrowserSession:
    """Get or create the singleton BrowserSession instance (call from lifespan)."""
    global _session_instance
    if _session_instance is None:
        _session_instance = BrowserSession()
    return _session_instance


async def shutdown_browser_session() -> None:
    """Shutdown hook for FastAPI lifespan (call in finally block)."""
    global _session_instance
    if _session_instance is not None:
        await _session_instance.close()
        _session_instance = None
