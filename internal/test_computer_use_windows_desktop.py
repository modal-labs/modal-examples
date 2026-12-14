import importlib
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import modal
import pytest


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("13_sandboxes.cua.computer_use_windows_desktop")


@pytest.mark.parametrize(
    ("saved", "verified"),
    [
        ("\r\nMicrosoft Windows [Version 10.0.26100.1742]\r\n", True),
        ("Microsoft Windows [Version 10.0.26100.0000]", False),
        (None, False),
    ],
)
def test_verify_version(example, saved, verified):
    sandbox = Mock()
    process = sandbox.exec.return_value
    process.wait.return_value = 0
    process.stdout.read.return_value = "\nMicrosoft Windows [Version 10.0.26100.1742]\n"
    read = sandbox.filesystem.read_text
    if saved is None:
        read.side_effect = modal.exception.SandboxFilesystemNotFoundError("Missing")
    else:
        read.return_value = saved
    assert example.verify_version(sandbox) is verified
    read.assert_called_once_with("/ModalDemo/windows-version.txt")


def test_live_view_keeps_auth_on_the_websocket(example):
    sandbox = Mock()
    credentials = sandbox.create_connect_token.return_value
    credentials.url = "https://example.com/"
    credentials.token = "token+/="
    view = urlsplit(example.live_view(sandbox))
    assert view.path == "/vnc.html"
    settings = parse_qs(view.query)
    socket = urlsplit(settings["path"][0])
    assert socket.path == "websockify"
    assert settings["view_only"] == ["1"]
    assert parse_qs(socket.query) == {
        "_modal_connect_token": settings["_modal_connect_token"]
    }
