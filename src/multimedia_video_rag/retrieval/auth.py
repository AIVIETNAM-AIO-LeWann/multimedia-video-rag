"""Sign-in for the local web UI: one admin account and in-memory sessions."""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections.abc import Callable

COOKIE = "kairos_session"
SESSION_SECONDS = 12 * 3600
MAX_FAILURES = 5
LOCK_SECONDS = 30


class Locked(Exception):
    """Too many wrong passwords in a row."""


class Auth:
    """shortcut: one account, secret and sessions live in memory (sessions end when the server
    restarts); move to a user store and hashed passwords when a second account is needed."""

    def __init__(
        self,
        password: str,
        username: str = "admin",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not password:
            raise ValueError("password must not be empty")
        self.username = username
        self.password = password
        self.clock = clock
        self.sessions: dict[str, float] = {}
        self.failures = 0
        self.locked_until = 0.0
        self.mutex = threading.Lock()

    def login(self, username: str, password: str) -> str | None:
        """Return a session token, or None for wrong credentials; Locked after repeated failures."""
        with self.mutex:
            now = self.clock()
            if now < self.locked_until:
                raise Locked(
                    f"Too many attempts. Try again in {int(self.locked_until - now) + 1} s."
                )
            right_user = hmac.compare_digest(username.encode(), self.username.encode())
            right_password = hmac.compare_digest(password.encode(), self.password.encode())
            if not (right_user and right_password):
                self.failures += 1
                if self.failures >= MAX_FAILURES:
                    self.failures = 0
                    self.locked_until = now + LOCK_SECONDS
                return None
            self.failures = 0
            self.sessions = {t: end for t, end in self.sessions.items() if end > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return token

    def valid(self, token: str | None) -> bool:
        if not token:
            return False
        with self.mutex:
            end = self.sessions.get(token)
            if end is None:
                return False
            if end <= self.clock():
                del self.sessions[token]
                return False
            return True

    def logout(self, token: str | None) -> None:
        with self.mutex:
            self.sessions.pop(token or "", None)
