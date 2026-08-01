#!/usr/bin/env python3
"""Fetch the GameScript libraries the bridge imports, using OpenTTD's own downloader.

The bridge routes roads with **Pathfinder.Road**, the standard OpenTTD road
pathfinder. It and its two dependencies stopped shipping with the game years ago
and live on BaNaNaS instead:

    Pathfinder.Road v4  ->  Graph.AyStar v6  ->  Queue.BinaryHeap v1

They are GPL v2. Downloading them rather than committing them keeps three
separately-licensed packages out of this repository, and keeps the benchmark
honest about what it wrote and what it merely uses. It is also the mechanism
OpenTTD provides: the same content service that ships NewGRFs and AIs.

Pinned by **unique id and md5**, not by the catalogue's row id -- that id is
assigned by the content server and is not stable. A checksum mismatch is a hard
failure: silently pathfinding with a different library version would change every
route an agent builds and nothing downstream would notice.

    python scripts/fetch_script_libraries.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from benchmark.env.openttd.admin_client import AdminClient  # noqa: E402
from benchmark.env.openttd.process import (  # noqa: E402
    OpenTTDServer,
    ServerConfig,
    discover_binary,
)

#: (name, unique id, md5) for each library, as the content service reports them.
#: The md5 is the whole point of this table: it is what makes "the pathfinder"
#: mean one specific implementation rather than whatever is current.
LIBRARIES: tuple[tuple[str, str, str], ...] = (
    ("Pathfinder.Road", "4F524650", "AC98AD57F8F0C70687520D4823BCC536"),
    ("Graph.AyStar", "2A414747", "D8868B0F4AFB22A0405AC4742E4237EF"),
    ("Queue.BinaryHeap", "48425147", "98B83FDD02596D0C4DBE9CB0763B9992"),
)

#: The catalogue's own name for a GameScript library. Not "Game Script library",
#: which is what it looks like it should be and matches nothing.
GS_LIBRARY = "GS library"

CATALOGUE_WAIT = 8.0
DOWNLOAD_WAIT = 20.0


class FetchFailed(RuntimeError):
    """Raised when the libraries could not be obtained."""


def _catalogue(client: AdminClient) -> list[list[str]]:
    client.rcon("content update", timeout=60.0)
    time.sleep(CATALOGUE_WAIT)
    rows = client.rcon("content state", timeout=90.0)
    return [[cell.strip() for cell in row.split(",")] for row in rows[1:]]


def _select(client: AdminClient, rows: list[list[str]]) -> list[str]:
    """Select exactly our three packages, by unique id and checksum."""
    selected: list[str] = []
    for name, unique_id, md5 in LIBRARIES:
        matches = [
            row
            for row in rows
            if len(row) >= 6
            and row[1] == GS_LIBRARY
            and row[4].upper() == unique_id
            and row[5].upper() == md5
        ]
        if not matches:
            near = [row for row in rows if len(row) >= 4 and row[3] == name]
            raise FetchFailed(
                f"{name} ({unique_id}/{md5}) is not in the content catalogue as a "
                f"{GS_LIBRARY!r}. Rows naming it: "
                + ("; ".join(",".join(row) for row in near) or "none")
            )
        client.rcon(f"content select {matches[0][0]}", timeout=30.0)
        selected.append(f"{name} (id {matches[0][0]})")
    return selected


def _personal_dir() -> Path:
    """Where OpenTTD unpacks downloaded content.

    Not the directory passed to ``-c``: content goes to the *personal* data
    directory, which is platform-specific. Looking only beside the config file
    finds nothing and reads as a failed download.
    """
    if sys.platform == "darwin":
        return Path.home() / "Documents" / "OpenTTD"
    return Path.home() / ".local" / "share" / "openttd"


def _downloaded(root: Path) -> list[Path]:
    """The library archives OpenTTD fetched.

    Content is *not* unpacked -- OpenTTD reads scripts straight out of the tar,
    so looking for an extracted ``library.nut`` finds nothing and reads as a
    failed download even when all three arrived.
    """
    return sorted(
        path for path in root.rglob("content_download/game/library/*") if path.suffix == ".tar"
    )


def fetch(destination: Path, *, binary: str, port: int) -> list[Path]:
    with tempfile.TemporaryDirectory(prefix="openttd-content-") as scratch:
        work = Path(scratch) / "server"
        server = OpenTTDServer(
            ServerConfig(binary=binary, work_dir=work, admin_port=port, game_port=port + 1)
        )
        server.start()
        client = AdminClient(port=port, password="openttd-bench")
        client.connect()
        try:
            rows = _catalogue(client)
            if not rows:
                raise FetchFailed(
                    "the content catalogue came back empty; the content service is "
                    "unreachable from here"
                )
            for line in _select(client, rows):
                print(f"  selected {line}")
            print("  downloading...")
            for line in client.rcon("content download", timeout=180.0):
                print(f"    {line.strip()}")
            time.sleep(DOWNLOAD_WAIT)
            found = _downloaded(work) or _downloaded(_personal_dir())
            if not found:
                raise FetchFailed(
                    f"no library archives under {work} or {_personal_dir()}. The "
                    "download was announced but nothing landed.\n"
                    "Server log tail:\n" + server.read_log(lines=25)
                )
        finally:
            client.close()
            server.stop()

        destination.mkdir(parents=True, exist_ok=True)
        installed: list[Path] = []
        for source in found:
            target = destination / source.name
            shutil.copy2(source, target)
            installed.append(target)
        return installed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        default=str(REPO / "benchmark" / "openttd" / "game" / "library"),
        help="where to install the libraries (default: alongside the bridge)",
    )
    parser.add_argument("--port", type=int, default=3996, help="admin port for the fetch server")
    args = parser.parse_args(argv)

    binary = discover_binary()
    if binary is None:
        print("FAIL no OpenTTD binary; run scripts/fetch_openttd.sh first", file=sys.stderr)
        return 1

    destination = Path(args.destination)
    try:
        installed = fetch(destination, binary=binary, port=args.port)
    except FetchFailed as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1

    print(f"\nOK   {len(installed)} library/ies in {destination}")
    for path in installed:
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
