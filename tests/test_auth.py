"""Sign-in: the Auth class and the 401 gate in scripts/serve_ui.py."""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from multimedia_video_rag.retrieval.auth import (
    LOCK_SECONDS,
    MAX_FAILURES,
    SESSION_SECONDS,
    Auth,
    Locked,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_ui.py"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_login_session_and_logout() -> None:
    auth = Auth("pw", clock=Clock())
    assert auth.login("admin", "wrong") is None
    assert auth.login("root", "pw") is None
    token = auth.login("admin", "pw")
    assert token and auth.valid(token)
    assert not auth.valid("other") and not auth.valid(None)
    auth.logout(token)
    assert not auth.valid(token)


def test_session_expires() -> None:
    clock = Clock()
    auth = Auth("pw", clock=clock)
    token = auth.login("admin", "pw")
    clock.now += SESSION_SECONDS + 1
    assert not auth.valid(token)


def test_lockout_after_repeated_failures_then_recovers() -> None:
    clock = Clock()
    auth = Auth("pw", clock=clock)
    for _ in range(MAX_FAILURES):
        assert auth.login("admin", "bad") is None
    with pytest.raises(Locked):
        auth.login("admin", "pw")  # even the right password waits out the lock
    clock.now += LOCK_SECONDS + 1
    assert auth.login("admin", "pw")


def test_empty_password_is_refused() -> None:
    with pytest.raises(ValueError):
        Auth("")


@pytest.fixture
def server():
    spec = importlib.util.spec_from_file_location("serve_ui", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    app = SimpleNamespace(info=lambda: {"videos": 1})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(app, Auth("pw")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port: int, method: str, path: str, body: dict | None = None, cookie: str = ""):
    conn = http.client.HTTPConnection("127.0.0.1", port)
    headers = {"Cookie": cookie} if cookie else {}
    conn.request(method, path, json.dumps(body) if body is not None else None, headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, response.getheader("Set-Cookie"), data


def test_api_needs_a_session(server) -> None:
    assert call(server, "GET", "/")[0] == 200  # the page itself shows the sign-in form
    for method, path in [("GET", "/api/info"), ("GET", "/api/me"), ("GET", "/img/0")]:
        assert call(server, method, path)[0] == 401
    assert call(server, "POST", "/api/search", {"query": "x"})[0] == 401


def test_login_cookie_opens_the_api_and_logout_closes_it(server) -> None:
    status, _, _ = call(server, "POST", "/api/login", {"username": "admin", "password": "bad"})
    assert status == 401
    status, cookie, data = call(
        server, "POST", "/api/login", {"username": "admin", "password": "pw"}
    )
    assert status == 200 and json.loads(data)["role"] == "Administrator"
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    session = cookie.split(";")[0]
    assert call(server, "GET", "/api/me", cookie=session)[0] == 200
    assert call(server, "GET", "/api/info", cookie=session)[0] == 200
    assert call(server, "POST", "/api/logout", {}, cookie=session)[0] == 200
    assert call(server, "GET", "/api/info", cookie=session)[0] == 401


def test_non_object_login_body_is_a_client_error(server) -> None:
    assert call(server, "POST", "/api/login", [1, 2])[0] == 400


def test_oversized_body_is_refused_before_anything_else(server) -> None:
    body = {"query": "x" * 12_000_001}  # above MAX_BODY of serve_ui.py
    assert call(server, "POST", "/api/search", body)[0] == 413
