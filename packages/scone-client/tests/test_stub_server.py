"""The stub server's own behaviour: a client that hangs up is not an error worth a traceback."""

import socket
import struct
import threading
import time

import pytest

from stub_server import StubScone


def reset(host: str, port: int) -> None:
    """Open a connection, send half a request line and reset it."""
    with socket.create_connection((host, port), timeout=5) as connection:
        connection.sendall(b"GET /v1/ha")
        time.sleep(0.05)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


def settled(before: int) -> None:
    deadline = time.monotonic() + 10
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.01)


def test_a_reset_connection_prints_nothing(capsys: pytest.CaptureFixture) -> None:
    before = threading.active_count() + 1
    with StubScone() as stub:
        host, port = stub._server.server_address[:2]
        reset(host, port)
        settled(before)
        assert threading.active_count() == before
    assert capsys.readouterr().err == ""


def test_any_other_failure_in_a_handler_is_still_shown(capsys: pytest.CaptureFixture) -> None:
    with StubScone() as stub:
        try:
            raise ValueError("a bug in the stub")
        except ValueError:
            stub._server.handle_error(None, ("127.0.0.1", 1))
    assert "a bug in the stub" in capsys.readouterr().err
