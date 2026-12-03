"""The logo: drawn in Studio and written as a Windows icon for shortcuts."""

import struct
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from tunehive.studio.logo import ICO_FILE, LOGO_FILE, ico_bytes, logo_icon, logo_pixmap, main


def test_the_logo_draws_at_every_size(qapp: QApplication) -> None:
    assert LOGO_FILE.is_file()
    pixmap = logo_pixmap(32)
    assert (pixmap.width(), pixmap.height()) == (32, 32)
    image = pixmap.toImage()
    assert image.pixelColor(16, 16).alpha() == 255  # the cell is filled
    assert image.pixelColor(0, 0).alpha() == 0  # the corners stay transparent
    assert not logo_icon().isNull()


def test_the_icon_file_holds_one_png_per_size(qapp: QApplication) -> None:
    data = ico_bytes((16, 256))
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind, count) == (0, 1, 2)
    first = struct.unpack_from("<BBBBHHII", data, 6)
    second = struct.unpack_from("<BBBBHHII", data, 22)
    assert (first[0], second[0]) == (16, 0)  # 0 stands for 256
    assert data[first[7] : first[7] + 8] == b"\x89PNG\r\n\x1a\n"
    assert second[7] + second[6] == len(data)


def test_the_command_writes_the_icon_in_the_current_folder(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main() == 0
    assert (tmp_path / ICO_FILE).read_bytes()[:4] == bytes([0, 0, 1, 0])
