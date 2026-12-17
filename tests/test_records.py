"""records.replace_retry: os.replace thử lại khi Windows báo PermissionError."""
import os

import pytest

import records


def test_replace_retry_recovers_and_warns(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.csv"
    src.write_text("x")
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        real(a, b)

    monkeypatch.setattr(records.os, "replace", flaky)
    with pytest.warns(RuntimeWarning, match="thử lại") as w:
        records.replace_retry(src, dst, wait=0)
    assert len(calls) == 3 and len(w) == 2
    assert dst.read_text() == "x" and not src.exists()


def test_replace_retry_gives_up(tmp_path, monkeypatch):
    def always(a, b):
        raise PermissionError("locked")

    monkeypatch.setattr(records.os, "replace", always)
    with pytest.warns(RuntimeWarning), pytest.raises(PermissionError):
        records.replace_retry(tmp_path / "a", tmp_path / "b", tries=3, wait=0)
