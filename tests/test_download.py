"""Unit tests for src/data/download, with local files instead of OSF."""
import hashlib

import pytest

from src.data import download


def test_fetch_keeps_an_intact_file(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\n1,2\n")
    expected = hashlib.md5(b"x,y\n1,2\n").hexdigest()
    assert download.fetch("a.csv", "unused", expected, tmp_path) == "kept"


def test_fetch_downloads_and_checks_the_checksum(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "abc").write_bytes(b"payload")
    out = tmp_path / "raw"
    out.mkdir()
    monkeypatch.setattr(download, "DOWNLOAD", source.as_uri() + "/{guid}")
    good = hashlib.md5(b"payload").hexdigest()
    assert download.fetch("b.csv", "abc", good, out) == "downloaded"
    assert (out / "b.csv").read_bytes() == b"payload"
    with pytest.raises(ValueError, match="md5"):
        download.fetch("c.csv", "abc", "0" * 32, out)
    assert not list(out.glob("c.csv*"))  # nothing half-written is left behind
