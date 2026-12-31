import base64
import hashlib
import io
from pathlib import Path

import pytest

from cloudproof import download
from cloudproof.download import RemoteFile, fetch, fetch_with_retry


def remote_for(content: bytes) -> RemoteFile:
    md5 = base64.b64encode(hashlib.md5(content).digest()).decode()
    return RemoteFile("folder/image.tif", len(content), md5)


def serve(monkeypatch: pytest.MonkeyPatch, content: bytes) -> list[str]:
    calls = []

    def urlopen(url: str, timeout: int) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    return calls


def test_fetch_saves_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = serve(monkeypatch, b"pixels")
    remote = remote_for(b"pixels")
    assert fetch(remote, tmp_path)
    assert (tmp_path / remote.name).read_bytes() == b"pixels"
    assert not fetch(remote, tmp_path)
    assert len(calls) == 1


def test_fetch_rejects_corrupt_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, b"broken")
    with pytest.raises(OSError, match="Checksum mismatch"):
        fetch(remote_for(b"pixels"), tmp_path)
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_retry_recovers_from_dropped_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [ConnectionResetError(), io.BytesIO(b"pix"), io.BytesIO(b"pixels")]

    def urlopen(url: str, timeout: int) -> io.BytesIO:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    remote = remote_for(b"pixels")
    assert fetch_with_retry(remote, tmp_path)
    assert (tmp_path / remote.name).read_bytes() == b"pixels"


def test_retry_gives_up_when_connection_stays_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, timeout: int) -> io.BytesIO:
        raise ConnectionResetError

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    with pytest.raises(ConnectionResetError):
        fetch_with_retry(remote_for(b"pixels"), tmp_path)
