"""Reading and rewriting the pictures OpenTTD saves.

Exists for one reason: a minimap screenshot comes out **mirrored**. OpenTTD walks
the map right to left when it draws one, so a station the benchmark calls
``[84, 204]`` lands at pixel ``[172, 203]`` -- and 256 - 84 is 172. Every
coordinate in an observation, an action and a transcript uses the other
convention, so a picture left as it is contradicts the rest of the run.

Flipping it back is not drawing a map: every pixel is still OpenTTD's, in
OpenTTD's colours. Only the order of the columns changes.

PNG is read and written here with :mod:`zlib` alone because the benchmark has no
third-party runtime dependencies, and a 256x256 minimap is 65,536 pixels, which
is nothing.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: Bytes per pixel for each PNG colour type, at 8 bits per channel.
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


class UnreadablePicture(ValueError):
    """Raised when a file is not a PNG this module can rewrite."""


def _paeth(left: int, up: int, upleft: int) -> int:
    estimate = left + up - upleft
    from_left, from_up, from_upleft = (
        abs(estimate - left), abs(estimate - up), abs(estimate - upleft)
    )
    if from_left <= from_up and from_left <= from_upleft:
        return left
    return up if from_up <= from_upleft else upleft


def read_png(path: Path) -> tuple[int, int, list[list[tuple[int, int, int]]]]:
    """A PNG as ``(width, height, rows of RGB)``.

    Handles the 8-bit colour types OpenTTD writes: palette and truecolour, plus
    greyscale for completeness. Interlaced files are refused rather than decoded
    wrongly -- OpenTTD does not write them.
    """
    data = path.read_bytes()
    if data[:8] != PNG_MAGIC:
        raise UnreadablePicture(f"{path} is not a PNG")

    position, compressed, palette = 8, bytearray(), None
    width = height = depth = colour = interlace = 0
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        body = data[position + 8:position + 8 + length]
        if kind == b"IHDR":
            width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", body[:13])
        elif kind == b"PLTE":
            palette = [tuple(body[at:at + 3]) for at in range(0, len(body), 3)]
        elif kind == b"IDAT":
            compressed += body
        elif kind == b"IEND":
            break
        position += 12 + length

    if depth != 8:
        raise UnreadablePicture(f"{path} is {depth} bits per channel, expected 8")
    if interlace:
        raise UnreadablePicture(f"{path} is interlaced")
    if colour not in CHANNELS:
        raise UnreadablePicture(f"{path} has unsupported colour type {colour}")
    if colour == 3 and not palette:
        raise UnreadablePicture(f"{path} is paletted but carries no palette")

    channels = CHANNELS[colour]
    raw = zlib.decompress(bytes(compressed))
    stride = width * channels
    rows: list[list[tuple[int, int, int]]] = []
    previous = bytearray(stride)
    at = 0
    for _ in range(height):
        method = raw[at]
        line = bytearray(raw[at + 1:at + 1 + stride])
        at += 1 + stride
        if method:
            for index in range(stride):
                left = line[index - channels] if index >= channels else 0
                up = previous[index]
                upleft = previous[index - channels] if index >= channels else 0
                if method == 1:
                    line[index] = (line[index] + left) & 0xFF
                elif method == 2:
                    line[index] = (line[index] + up) & 0xFF
                elif method == 3:
                    line[index] = (line[index] + (left + up) // 2) & 0xFF
                elif method == 4:
                    line[index] = (line[index] + _paeth(left, up, upleft)) & 0xFF
                else:
                    raise UnreadablePicture(f"{path} uses filter {method}")
        previous = line
        if colour == 3:
            rows.append([palette[value] for value in line])
        elif colour in (2, 6):
            rows.append([tuple(line[at2:at2 + 3]) for at2 in range(0, stride, channels)])
        else:
            rows.append([(value, value, value) for value in line[::channels]])
    return width, height, rows


def write_png(path: Path, rows: list[list[tuple[int, int, int]]]) -> Path:
    """Write rows of RGB as a truecolour PNG, unfiltered."""
    height = len(rows)
    width = len(rows[0]) if height else 0
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter: none
        for red, green, blue in row:
            raw += bytes((red, green, blue))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    path.write_bytes(
        PNG_MAGIC
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    return path


def unmirror(path: Path) -> Path:
    """Flip a minimap left to right, so it agrees with the game's coordinates.

    OpenTTD draws a minimap screenshot from the far edge inwards, so the picture
    is a mirror image of the map an agent is playing on. Left as it is, a station
    the transcript places at ``[84, 204]`` appears on the opposite side of the
    picture.
    """
    _, _, rows = read_png(path)
    return write_png(path, [list(reversed(row)) for row in rows])
