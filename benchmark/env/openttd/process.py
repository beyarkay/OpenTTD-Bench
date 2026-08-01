"""Launching and supervising a headless OpenTTD server.

Everything in here was determined against a real OpenTTD 14.1 build, and two
findings are worth stating because both are easy to get wrong and neither is
obvious from the documentation:

1. **The admin password does not live in ``openttd.cfg``.** It is
   ``network.admin_password`` in a separate ``secrets.cfg``, which OpenTTD places
   in its *config directory* -- the directory containing the file passed to ``-c``.
2. **``secrets.cfg`` must carry an ``ini_version``.** Without a ``[version]``
   section OpenTTD treats the file as pre-split legacy format and ignores the
   password entirely, so the admin listener never opens and the port stays closed
   with no error message anywhere. This cost real debugging time; see
   ``docs/openttd-setup.md``.

The admin listener only opens when the password is non-empty, so both of the above
have to be right before an admin client can connect at all.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The ``ini_version`` OpenTTD 14.x writes. Must be present in **both**
#: openttd.cfg and secrets.cfg -- see the module docstring for why.
CONFIG_INI_VERSION = 7

#: Retained name for the same value; the version block is not secrets-specific.
SECRETS_INI_VERSION = CONFIG_INI_VERSION

DEFAULT_GAME_PORT = 3979
DEFAULT_ADMIN_PORT = 3977


class OpenTTDLaunchError(RuntimeError):
    """Raised when the server cannot be started or does not become ready."""


@dataclass
class ServerConfig:
    """Everything that determines what the server does.

    Recorded in the run manifest, because all of it changes results.
    """

    #: Path to the ``openttd`` binary.
    binary: str
    #: Working directory for config, saves and logs.
    work_dir: Path
    admin_password: str = "openttd-bench"
    admin_port: int = DEFAULT_ADMIN_PORT
    game_port: int = DEFAULT_GAME_PORT
    #: Map generation seed, passed as ``-G``. Part of the run's identity, and the
    #: only thing that varies between episodes: everything else about the world is
    #: left to OpenTTD, exactly as clicking "New Game" leaves it.
    seed: int = 0
    #: Directory holding the GameScript to install, e.g. the bench bridge.
    gamescript_source: Path | None = None
    #: The GameScript's registered name. This is the key OpenTTD matches in the
    #: ``[game_scripts]`` config section, and it must contain no spaces: the ini
    #: reader truncates the key at the first space and then reports the script as
    #: "no longer found" with no further explanation.
    gamescript_name: str = "OpenTTD-Bench-Bridge"
    #: Settings passed to the GameScript, as OpenTTD's ``key=value,key=value``.
    gamescript_settings: dict[str, Any] = field(default_factory=dict)
    #: Directory holding the seat AI, which exists only to found the company the
    #: bridge acts as. See ``benchmark/openttd/ai/openttd_bench_seat/info.nut``.
    seat_ai_source: Path | None = None
    #: Directory of GameScript library archives (``*.tar``) the bridge imports.
    #: Fetched by ``scripts/fetch_script_libraries.py``; without them the bridge's
    #: ``import("pathfinder.road", ...)`` fails and the script never loads.
    script_library_source: Path | None = None
    seat_ai_name: str = "OpenTTD-Bench-Seat"
    #: Number of built-in AI opponents to start.
    ai_opponents: int = 0
    #: OpenTTD ``-d`` debug levels, e.g. ``{"script": 4}``. Script debugging is on
    #: by default because it is the only way a Squirrel exception in the bridge
    #: becomes visible: without it a crashed GameScript looks identical to a slow
    #: one -- the harness simply waits for a reply that will never come.
    debug_levels: dict[str, int] = field(default_factory=lambda: {"script": 4})
    startup_timeout: float = 120.0
    #: Savegame to load instead of generating a map, passed as ``-g``. When set,
    #: ``seed`` and every map-generation setting are inert: the world comes from
    #: the file. The seat AI is not started either -- the savegame already has the
    #: company, and starting a second one would put a stranger in the game.
    load_savegame: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "binary": str(self.binary),
            "admin_port": self.admin_port,
            "game_port": self.game_port,
            "seed": self.seed,
            "load_savegame": str(self.load_savegame) if self.load_savegame else None,
            "debug_levels": dict(self.debug_levels),
            "gamescript_name": self.gamescript_name,
            "gamescript_settings": dict(self.gamescript_settings),
            "seat_ai_name": self.seat_ai_name,
        }


class OpenTTDServer:
    """A headless OpenTTD process."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.work_dir = Path(config.work_dir)
        self._process: subprocess.Popen[bytes] | None = None
        self.log_path = self.work_dir / "server.log"

    # -- configuration -----------------------------------------------------

    def write_config(self) -> None:
        """Write ``openttd.cfg`` and ``secrets.cfg`` into the working directory.

        Only what the harness structurally needs: the admin listener, the scripts,
        and a seed. Nothing here describes the world. The benchmark plays the game
        OpenTTD sets up when you click "New Game" -- 256x256 temperate, 1950,
        normal towns and industries, no competitors, a GBP 300,000 loan limit --
        and the seed is the only thing that varies, exactly as it would if you
        clicked the button twice.

        There used to be a translation layer turning scenario parameters into
        generator settings. Two thirds of what the scenarios asked for had no
        OpenTTD equivalent and was silently dropped, and three of the twenty-two
        generated an identical world under different names. A world description
        the game does not honour is a description of an experiment nobody ran.
        """
        self.work_dir.mkdir(parents=True, exist_ok=True)

        settings: dict[str, dict[str, Any]] = {
            "network": {
                "server_admin_port": self.config.admin_port,
                "server_port": self.config.game_port,
                # 0 = local: the server is not advertised anywhere.
                "server_game_type": 0,
                "server_name": "OpenTTD-Bench",
                "client_name": "OpenTTD-Bench",
                # No human is watching, so never pause and never wait for clients.
                "pause_on_join": "false",
                "min_active_clients": 0,
                "autoclean_companies": "false",
            },
            # The seed, and nothing else about the world. Every other generator
            # setting is left at OpenTTD's own default.
            "game_creation": {"generation_seed": self.config.seed},
            # The one game setting the harness changes, and it exists only because
            # OpenTTD runs in real time. The clock is stopped while the model
            # thinks -- otherwise a turn is thirty days plus however long inference
            # took, measured at 34 to 69 days across three runs, and a slow model
            # is handed more months to earn money in than a fast one. OpenTTD
            # refuses construction while paused below level 3 ("all commands"),
            # which would refuse every action the agent takes. It changes nothing
            # about a game that is running.
            "construction": {"command_pause_level": 3},
            "gui": {"autosave": "off"},
            # A GameScript only runs if it is *selected*, and selection lives here
            # rather than in any command-line flag. Copying the script into game/
            # makes it available; this line makes it run.
            "game_scripts": {
                self.config.gamescript_name: ",".join(
                    f"{key}={value}"
                    for key, value in sorted(self.config.gamescript_settings.items())
                )
            },
            # ai_in_multiplayer must be on or the seat AI cannot start on a
            # dedicated server, and with no AI there is no company to build as.
            "ai": {"ai_in_multiplayer": "true"},
            # Required, and not only in secrets.cfg: without a version block here
            # OpenTTD treats the whole configuration as pre-split legacy format and
            # ignores secrets.cfg outright, so the admin password never registers
            # and the listener never opens.
            "version": {"ini_version": CONFIG_INI_VERSION},
        }

        self._write_ini(self.work_dir / "openttd.cfg", settings)

        # The password must be here, with a version block, or the admin listener
        # silently never opens. See the module docstring.
        self._write_ini(
            self.work_dir / "secrets.cfg",
            {
                "network": {"admin_password": self.config.admin_password},
                "version": {"ini_version": CONFIG_INI_VERSION},
            },
        )

        if self.config.gamescript_source:
            self.install_script(self.config.gamescript_source, "game")
        if self.config.seat_ai_source:
            self.install_script(self.config.seat_ai_source, "ai")
        if self.config.script_library_source:
            self.install_script_libraries(self.config.script_library_source)

    @staticmethod
    def _write_ini(path: Path, sections: dict[str, dict[str, Any]]) -> None:
        lines: list[str] = []
        for section in sorted(sections):
            lines.append(f"[{section}]")
            for key in sorted(sections[section]):
                lines.append(f"{key} = {sections[section][key]}")
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")

    def install_script(self, source: Path, kind: str) -> Path:
        """Copy a GameScript or AI into the server's ``game/`` or ``ai/``.

        Copied rather than symlinked: OpenTTD scans these directories at startup and
        a dangling link in a reused working directory fails in a way that looks like
        a script bug rather than a setup problem.
        """
        source = Path(source)
        if not source.is_dir():
            raise OpenTTDLaunchError(f"script source {source} is not a directory")
        destination = self.work_dir / kind / source.name
        if destination.exists():
            shutil.rmtree(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
        return destination

    def install_script_libraries(self, source: Path) -> list[Path]:
        """Copy GameScript library archives into ``game/library/``.

        Copied as tars, unextracted, because that is how OpenTTD ships and reads
        script content -- unpacking them would put files where nothing looks for
        them.

        A missing library is not a startup error: OpenTTD loads the GameScript,
        the import fails inside Squirrel, and the script dies quietly. The harness
        then waits for a bridge that will never announce itself, which reads as a
        hang. So this reports what it installed and the caller checks.
        """
        source = Path(source)
        if not source.is_dir():
            return []
        destination = self.work_dir / "game" / "library"
        destination.mkdir(parents=True, exist_ok=True)
        installed: list[Path] = []
        for archive in sorted(source.glob("*.tar")):
            target = destination / archive.name
            shutil.copy2(archive, target)
            installed.append(target)
        return installed

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Launch the server and wait for the admin port to accept connections."""
        binary = Path(self.config.binary)
        if not binary.exists():
            raise OpenTTDLaunchError(
                f"the OpenTTD binary {binary} does not exist. "
                "Run scripts/fetch_openttd.sh to download a pinned release."
            )

        # A server already listening on our admin port is somebody else's game: the
        # harness would connect, drive it, and report results for a world it did
        # not create. Refuse rather than silently measure the wrong thing.
        if self.admin_port_is_open():
            raise OpenTTDLaunchError(
                f"something is already listening on admin port {self.config.admin_port}. "
                "That is usually a server left over from an earlier run; stop it, or set a "
                "different admin_port. Attaching to it would produce results for a world "
                "this run did not generate."
            )

        self.write_config()
        command = [
            str(binary),
            "-D",                                    # dedicated server
            "-x",                                    # never write config back
            "-c", str(self.work_dir / "openttd.cfg"),
        ]
        if self.config.load_savegame is not None:
            savegame = Path(self.config.load_savegame)
            if not savegame.exists():
                raise OpenTTDLaunchError(
                    f"the savegame {savegame} does not exist, so the episode it holds "
                    "cannot be resumed. Delete the checkpoint to start the episode over."
                )
            # A savegame OpenTTD cannot read is not a launch failure: it generates
            # a fresh map instead and starts normally. Nothing downstream can tell
            # the difference, so an episode would silently resume into a different
            # world. Refusing on an obviously-unreadable file catches the case this
            # actually happened in -- a save moved before the game finished writing.
            if savegame.stat().st_size == 0:
                raise OpenTTDLaunchError(
                    f"the savegame {savegame} is empty. OpenTTD would silently "
                    "generate a fresh map instead of refusing, so the episode would "
                    "resume into a world unrelated to the one it left."
                )
            # No -G: the world comes from the file, and passing a generation seed
            # alongside it would suggest it still applied.
            command += ["-g", str(savegame)]
        else:
            # Seed only. The start year is OpenTTD's own default (1950), like
            # every other property of the world.
            command += ["-G", str(self.config.seed)]
        if self.config.debug_levels:
            command += [
                "-d",
                ",".join(
                    f"{name}={level}"
                    for name, level in sorted(self.config.debug_levels.items())
                ),
            ]

        with self.log_path.open("wb") as log:
            self._process = subprocess.Popen(
                command,
                cwd=str(binary.parent),
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                # Its own process group, so terminating the benchmark does not
                # leave an orphaned server holding the port.
                start_new_session=True,
                env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
            )

        if not self.wait_for_admin_port(timeout=self.config.startup_timeout):
            tail = self.read_log(lines=25)
            self.stop()
            raise OpenTTDLaunchError(
                f"OpenTTD did not open its admin port on {self.config.admin_port} within "
                f"{self.config.startup_timeout:.0f}s.\n"
                "The usual cause is a missing or malformed secrets.cfg -- the admin listener "
                "only opens when network.admin_password is set AND the file carries a "
                "[version] ini_version block.\n"
                f"Last log lines:\n{tail}"
            )

        # A loaded savegame already contains the company the bridge acts as.
        # Starting the seat AI again would found a second one, and the bridge
        # would then be building for a company that owns none of the network.
        if self.config.load_savegame is None:
            self.start_seat_ai()

    def start_seat_ai(self) -> None:
        """Found the company the GameScript bridge will act as.

        A dedicated server has no companies until a client joins or an AI starts,
        and nothing in the GameScript API founds one -- so without this the bridge
        loads, answers, and fails every construction call with an invalid company.
        """
        if not self.config.seat_ai_source:
            return
        self.console(f"start_ai {self.config.seat_ai_name}")

    def admin_port_is_open(self) -> bool:
        with socket.socket() as probe:
            probe.settimeout(1.0)
            return probe.connect_ex(("127.0.0.1", self.config.admin_port)) == 0

    def wait_for_admin_port(self, *, timeout: float = 120.0, interval: float = 0.5) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                return False
            with socket.socket() as probe:
                probe.settimeout(1.0)
                if probe.connect_ex(("127.0.0.1", self.config.admin_port)) == 0:
                    return True
            time.sleep(interval)
        return False

    def console(self, command: str) -> None:
        """Send a console command on stdin.

        Useful before an admin client is connected -- for instance to start the
        GameScript or AI opponents during setup.
        """
        if self._process is None or self._process.stdin is None:
            raise OpenTTDLaunchError("the server is not running")
        self._process.stdin.write((command + "\n").encode("utf-8"))
        self._process.stdin.flush()

    def savegame_dir(self) -> Path:
        """Where OpenTTD writes the files ``save <name>`` produces."""
        return self.work_dir / "save"

    def find_savegame(self, name: str, *, timeout: float = 30.0) -> Path | None:
        """Locate the savegame ``save <name>`` wrote, once it is fully written.

        Two things make this more than a path join. OpenTTD resolves a bare save
        name against its own directory layout rather than the working directory,
        and that layout differs between platforms -- so the file is searched for
        rather than assumed.

        And ``rcon save`` answers "Map successfully saved" *before* the bytes are
        on disk. Taking the reply at its word yields a zero-byte file, which then
        moves into place as a checkpoint that silently fails to load: OpenTTD
        falls back to generating a fresh map, and the episode resumes into a world
        that has nothing to do with the one it left. So wait for the size to
        become non-zero and then stop changing.
        """
        stem = name[:-4] if name.endswith(".sav") else name
        deadline = time.monotonic() + timeout
        previous = -1
        while time.monotonic() < deadline:
            candidates = sorted(
                self.work_dir.rglob(f"{stem}.sav"), key=lambda path: path.stat().st_mtime
            )
            if candidates:
                size = candidates[-1].stat().st_size
                if size > 0 and size == previous:
                    return candidates[-1]
                previous = size
            time.sleep(0.2)
        return None

    def find_screenshot(self, *, since: float, timeout: float = 20.0) -> Path | None:
        """Locate the picture ``screenshot minimap`` wrote, once it is complete.

        Same two traps as a savegame, for the same reasons: OpenTTD chooses the
        directory, and the console command answers before the bytes are on disk.
        ``since`` is a modification time to look past, because the name repeats
        and a stale file from last turn looks exactly like this turn's.
        """
        deadline = time.monotonic() + timeout
        previous = -1
        while time.monotonic() < deadline:
            fresh = [
                path
                for path in self.work_dir.rglob("*.png")
                if path.stat().st_mtime > since
            ]
            if fresh:
                newest = max(fresh, key=lambda path: path.stat().st_mtime)
                size = newest.stat().st_size
                if size > 0 and size == previous:
                    return newest
                previous = size
            time.sleep(0.2)
        return None

    def stop(self, *, timeout: float = 15.0) -> None:
        """Terminate the server, escalating to SIGKILL if it will not exit."""
        if self._process is None:
            return
        process = self._process
        self._process = None
        if process.poll() is not None:
            return
        try:
            if process.stdin is not None:
                try:
                    process.stdin.write(b"quit\n")
                    process.stdin.flush()
                except (BrokenPipeError, ValueError):
                    pass
            process.wait(timeout=min(5.0, timeout))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, ProcessLookupError, PermissionError):
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        finally:
            for stream in (process.stdin,):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def read_log(self, *, lines: int = 40) -> str:
        if not self.log_path.exists():
            return "(no log)"
        content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def __enter__(self) -> "OpenTTDServer":
        self.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self.stop()


def discover_binary(explicit: str | None = None) -> str | None:
    """Find an OpenTTD binary, preferring an explicit path.

    Searches, in order: the argument, ``OPENTTD_BINARY``, the vendored cache that
    ``scripts/fetch_openttd.sh`` populates, then ``PATH``. Returns ``None`` when
    nothing is found, so callers can produce their own message.
    """
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("OPENTTD_BINARY"):
        candidates.append(os.environ["OPENTTD_BINARY"])

    repo_root = Path(__file__).resolve().parents[3]
    cache = repo_root / ".cache" / "openttd"
    if cache.is_dir():
        # Linux releases put the binary at the top of the archive; the macOS
        # release ships an application bundle, so the executable is buried inside
        # it. Searching only the first layout finds nothing on a Mac and reports
        # it as "no OpenTTD binary" even though one was just downloaded.
        candidates.extend(str(path) for path in sorted(cache.glob("*/openttd")))
        candidates.extend(
            str(path) for path in sorted(cache.glob("*/*.app/Contents/MacOS/openttd"))
        )

    found = shutil.which("openttd")
    if found:
        candidates.append(found)

    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None
