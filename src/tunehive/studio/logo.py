"""The Tunehive logo (``tunehive/assets/logo.svg``) as Qt icons and pixmaps."""

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

LOGO_FILE = Path(__file__).resolve().parent.parent / "assets" / "logo.svg"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def logo_pixmap(size: int, device_pixel_ratio: float = 1.0) -> QPixmap:
    """The logo drawn sharply at ``size`` logical pixels."""
    pixels = max(1, round(size * device_pixel_ratio))
    pixmap = QPixmap(pixels, pixels)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(str(LOGO_FILE))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, pixels, pixels))
    painter.end()
    pixmap.setDevicePixelRatio(device_pixel_ratio)
    return pixmap


def logo_icon() -> QIcon:
    """The window and taskbar icon, at every usual size."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(logo_pixmap(size))
    return icon


def ico_bytes(sizes: tuple[int, ...] = (16, 24, 32, 48, 64, 256)) -> bytes:
    """A Windows ``.ico`` with one PNG image per size (for shortcuts and installers)."""
    images: list[bytes] = []
    for size in sizes:
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        logo_pixmap(size).toImage().save(buffer, "PNG")  # type: ignore[call-overload]  # str at runtime
        buffer.close()
        images.append(bytes(data.data()))
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = len(header) + 16 * len(sizes)
    entries = b""
    for size, png in zip(sizes, images, strict=True):
        side = 0 if size >= 256 else size  # 0 means 256 in the ICO format
        entries += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    return header + entries + b"".join(images)


def main(argv: list[str] | None = None) -> int:
    """``python -m tunehive.studio.logo OUT.ico``: write the logo as an icon file."""
    from PySide6.QtGui import QGuiApplication

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not args[0].lower().endswith(".ico"):
        print("usage: python -m tunehive.studio.logo OUT.ico", file=sys.stderr)
        return 2
    app = QGuiApplication.instance() or QGuiApplication([])
    Path(args[0]).write_bytes(ico_bytes())
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
