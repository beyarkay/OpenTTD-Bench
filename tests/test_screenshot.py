"""The pictures OpenTTD saves, and the one thing wrong with them.

A minimap screenshot is mirrored. OpenTTD draws it from the far edge inwards, so
a station the benchmark calls ``[84, 204]`` appears at pixel ``[172, 203]`` --
and 256 - 84 is 172, measured against a live server. Every coordinate in an
observation, an action and a transcript uses the other convention, so a picture
left as it is quietly contradicts the rest of the run.

Turning it back is not drawing a map: the pixels and their colours are still
OpenTTD's, only the column order changes. These tests hold that line -- the flip
happens, and nothing else about the picture does.
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.env.openttd.screenshot import (
    UnreadablePicture,
    read_png,
    unmirror,
    write_png,
)

GREEN = (64, 112, 12)
WATER = (28, 68, 140)
TOWN = (128, 0, 0)


def _map_like(width=16, height=8, mark=None):
    """A picture shaped like a minimap: green land, a water edge, one marked tile."""
    rows = [
        [WATER if y >= height - 2 else GREEN for y in [y] * width]
        for y in range(height)
    ]
    if mark is not None:
        rows[mark[1]][mark[0]] = TOWN
    return rows


class TestReadingAndWriting:
    def test_a_picture_survives_a_round_trip(self, tmp_path):
        rows = _map_like(mark=(3, 2))
        path = write_png(tmp_path / "m.png", rows)
        width, height, back = read_png(path)
        assert (width, height) == (16, 8)
        assert back == rows

    def test_a_paletted_picture_reads_as_colours(self, tmp_path):
        """OpenTTD writes minimaps with a palette; the flip has to survive that."""
        import struct

        palette = [GREEN, WATER, TOWN]
        pixels = bytearray()
        for y in range(4):
            pixels.append(0)
            for x in range(4):
                pixels.append(2 if (x, y) == (1, 1) else (1 if y == 3 else 0))

        def chunk(kind, body):
            return (struct.pack(">I", len(body)) + kind + body
                    + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF))

        path = tmp_path / "p.png"
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 3, 0, 0, 0))
            + chunk(b"PLTE", b"".join(bytes(c) for c in palette))
            + chunk(b"IDAT", zlib.compress(bytes(pixels)))
            + chunk(b"IEND", b"")
        )
        width, height, rows = read_png(path)
        assert (width, height) == (4, 4)
        assert rows[1][1] == TOWN
        assert rows[3][0] == WATER

    def test_something_that_is_not_a_png_says_so(self, tmp_path):
        path = tmp_path / "nope.png"
        path.write_bytes(b"not a picture at all")
        with pytest.raises(UnreadablePicture):
            read_png(path)


class TestUnmirroring:
    def test_a_tile_lands_where_the_game_says_it_is(self, tmp_path):
        """The whole point, in the arrangement measured against a live server: a
        station built at x=84 on a 256-wide map appeared at pixel x=172."""
        width = 256
        rows = [[GREEN] * width for _ in range(8)]
        rows[3][256 - 1 - 84] = TOWN
        path = write_png(tmp_path / "m.png", rows)

        unmirror(path)

        _, _, back = read_png(path)
        assert back[3][84] == TOWN, "the marked tile is not where the game puts it"
        assert back[3][256 - 1 - 84] == GREEN

    def test_rows_keep_their_order(self, tmp_path):
        """Only the columns are reversed. Flipping vertically as well would put
        the map upside down and still look plausible."""
        rows = _map_like(mark=(1, 0))
        path = write_png(tmp_path / "m.png", rows)
        unmirror(path)
        _, _, back = read_png(path)
        assert back[0][14] == TOWN
        assert all(pixel == WATER for pixel in back[7])

    def test_flipping_twice_gives_the_original_back(self, tmp_path):
        rows = _map_like(mark=(5, 1))
        path = write_png(tmp_path / "m.png", rows)
        unmirror(path)
        unmirror(path)
        _, _, back = read_png(path)
        assert back == rows

    def test_no_colour_is_invented_or_lost(self, tmp_path):
        """It is OpenTTD's picture; the flip must not become a re-rendering."""
        rows = _map_like(mark=(2, 2))
        path = write_png(tmp_path / "m.png", rows)
        before = {pixel for row in rows for pixel in row}
        unmirror(path)
        _, _, back = read_png(path)
        assert {pixel for row in back for pixel in row} == before
