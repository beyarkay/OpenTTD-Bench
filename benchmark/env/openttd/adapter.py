"""The OpenTTD environment adapter: the benchmark's only environment.

**Maturity: preview.** The closed loop -- headless startup, the admin-port
handshake and codec, the GameScript bridge's state extraction, action execution
and turn advance -- is exercised against a real OpenTTD 14.1 build, and models
have played full episodes through it. What is not yet established is the scoring
side: the scenario set has not been exercised enough against real OpenTTD for
its numbers to be treated as a model ranking. :meth:`reset` refuses to run
without ``allow_preview``, so nobody publishes one by accident.

The design is worth recording because it is the part that is genuinely hard in
vanilla OpenTTD. Only a **GameScript** can reach the admin port
(``GSAdmin.Send`` is game-script-only), and only something in a company's context
can build -- but ``GSCompanyMode`` gives a GameScript exactly that, and the
construction classes are available to game scripts as well as AIs. So one
GameScript is the whole bridge: no AI script, no second channel, no patched binary.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ...core.jsonio import dumps
from ...version import OPENTTD_PINNED_VERSION, PROTOCOL_VERSION
from ..actions import ACTION_NAMES, ACTIONS_BY_CATEGORY
from ..base import ActionOutcome, EnvironmentError_, TurnReport
from .admin_client import AdminClient
from .admin_protocol import UpdateFrequency, UpdateType
from .process import OpenTTDServer, ServerConfig, discover_binary
from .screenshot import unmirror
from .vocabulary import (
    MODE_TO_VEHICLE_KIND,
    TERRAIN_CODE_TO_NAME,
    cargo_id,
    cargo_label,
    cargo_map,
    vehicle_kind,
    vehicle_kind_for_mode,
)

#: Actions the GameScript bridge currently implements. Anything else is rejected
#: with an explanation rather than silently dropped, so a run against this
#: environment never reports an action as done when it was not.
BRIDGE_ACTIONS: frozenset[str] = frozenset(ACTION_NAMES)

#: Terrain rows fetched per request. Bounded so one reply stays a handful of
#: chunks; the grid is reassembled and cached on this side.
TERRAIN_PAGE_ROWS = 24

#: Actions that can change what a tile is. Taken from the action registry rather
#: than listed here, so a new way to build cannot forget to invalidate the map.
GROUND_CHANGING_ACTIONS: frozenset[str] = frozenset(ACTIONS_BY_CATEGORY["infrastructure"])

#: Used when the bridge is too old to report the game's own catchment radius.
#: OpenTTD's unmodified radius for every station type.
DEFAULT_STATION_COVERAGE = 4

#: How long one batch of actions may take. Generous because the work is real:
#: ConnectRoad runs OpenTTD's road pathfinder, and the longest route measured on
#: a default map took 54.2 seconds to find and build. A timeout below that turns
#: a slow success into a failed episode.
ACTION_TIMEOUT = 300.0

#: The GameScript bridge, installed fresh into every episode's working directory.
BRIDGE_SOURCE = Path(__file__).resolve().parents[2] / "openttd" / "game" / "openttd_bench"

#: GSOrder.OF_TRANSFER, as it arrives in a vehicle's reported order flags.
ORDER_FLAG_TRANSFER = 1 << 3

#: GSVehicle.VehicleState, named. BROKEN and CRASHED are why a route that looked
#: right stops earning, and the agent has no other way to see either.
VEHICLE_STATES: dict[int, str] = {
    0: "RUNNING",
    1: "STOPPED",
    2: "IN_DEPOT",
    3: "AT_STATION",
    4: "BROKEN",
    5: "CRASHED",
    255: "INVALID",
}




def _terrain_windows(
    terrain: Sequence[str],
    anchors: Sequence[tuple[int, int]],
    radius: int,
    width: int,
    height: int,
    names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """One square of ground per place, clipped to the map, without repeats.

    A window is emitted as its top-left ``origin`` and its rows, so the class of
    tile ``[x, y]`` inside it is ``rows[y - origin[1]][x - origin[0]]`` -- the same
    indexing as the full grid, over a smaller area.

    Each carries the names of the places it was drawn around, so an agent looking
    for the ground beside a particular coal mine can find that square by name
    rather than by testing eighty origins against a coordinate.

    Places cluster: an industry beside a town, three stations in one valley. A box
    already inside one that has been emitted is dropped, and its name is added to
    the box that covers it.
    """
    if not terrain:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[list[str]] = []
    for index, (x, y) in enumerate(anchors):
        left = max(0, x - radius)
        top = max(0, y - radius)
        right = min(width, x + radius + 1)
        bottom = min(height, y + radius + 1)
        if right <= left or bottom <= top:
            continue
        name = str(names[index]) if index < len(names) else ""
        covering = next(
            (
                position
                for position, kept in enumerate(boxes)
                if kept[0] <= left and kept[1] <= top
                and kept[2] >= right and kept[3] >= bottom
            ),
            None,
        )
        if covering is not None:
            if name and name not in labels[covering]:
                labels[covering].append(name)
            continue
        boxes.append((left, top, right, bottom))
        labels.append([name] if name else [])

    windows: list[dict[str, Any]] = []
    for (left, top, right, bottom), around in zip(boxes, labels):
        rows = [terrain[y][left:right] for y in range(top, min(bottom, len(terrain)))]
        if not rows:
            continue
        window: dict[str, Any] = {"origin": [left, top], "rows": rows}
        if around:
            window["around"] = around
        windows.append(window)
    return windows


def _terrain_changes(opening: Sequence[str], current: Sequence[str]) -> list[list[Any]]:
    """Tiles that are not what they were when the episode started.

    Measured against the opening map rather than against last turn, so a station
    built in month two is still visible in month twenty. Each entry is
    ``[x, y, code]``: what the tile is *now*.
    """
    if not opening or not current:
        return []
    changes: list[list[Any]] = []
    for y in range(min(len(opening), len(current))):
        was, now = opening[y], current[y]
        if was == now:
            continue
        for x in range(min(len(was), len(now))):
            if was[x] != now[x]:
                changes.append([x, y, now[x]])
    return changes


def bridge_digest() -> str:
    """A hash of the GameScript bridge's source.

    Recorded per run because the bridge *is* part of the environment, and it is
    re-read from the repository at the start of every episode. Editing it while a
    run is in flight therefore changes the game underneath the experiment, and
    nothing else would notice: it cost one 29-minute multi-seed run, where an
    episode died on an import that earlier episodes in the same run never had.

    A run whose episodes do not share this digest is not one experiment.
    """
    import hashlib

    digest = hashlib.blake2b(digest_size=16)
    for path in sorted(BRIDGE_SOURCE.rglob("*.nut")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class OpenTTDEnvironment:
    """Drives a headless OpenTTD server through the admin port."""

    name = "openttd"

    #: Set to True by a caller that accepts the preview limitations above. Without
    #: it, :meth:`reset` refuses, because producing leaderboard numbers from an
    #: unverified loop would undermine every comparison in the report.
    allow_preview: bool = False

    #: OpenTTD reports refusals in its own terms -- "tile (15, 40) is water; use
    #: BuildBridge to cross it" -- which is better feedback than a pre-check
    #: could synthesise, and it is the authority on its own rules besides.
    validates_actions: bool = True

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.allow_preview = bool(options.get("allow_preview", False))
        self._server: OpenTTDServer | None = None
        self._client: AdminClient | None = None
        self._scenario: Any = None
        self._turn = 0
        self._days_per_turn = 30
        self._date = "1950-01-01"
        self._state: dict[str, Any] = {}
        #: The map as it stands now, rescanned whenever the agent has changed
        #: ground. A full scan is 65,536 tiles and measures 6.5s, so it is only
        #: paid for after an action that could have altered a tile.
        self._terrain: list[str] = []
        #: The map as it stood when the episode began. Every turn's ``changes``
        #: list is measured against this rather than against the previous turn, so
        #: the agent sees everything it has built rather than only last month's
        #: work, and a resumed episode reports the same set as an unbroken one.
        self._terrain_opening: list[str] = []
        self._terrain_is_stale = False
        #: The ledger as it read at the end of the previous turn. OpenTTD reports
        #: income and expenses per quarter, so this is what a turn's own figures
        #: are counted from.
        self._quarter_reading: dict[str, Any] | None = None
        #: Set when an accepted action has changed the world since the last state
        #: fetch. The validator re-reads the observation after every accepted
        #: mutating action, so serving a stale one would judge later actions in a
        #: turn against a world that no longer exists.
        self._state_is_stale = False
        self._events: list[dict[str, Any]] = []
        self._done = False
        self._termination_reason = ""
        self._seed = 0
        self._work_dir: Path | None = None
        #: Bridges and tunnels built this episode. OpenTTD exposes no count of
        #: either, so they are tallied from the actions that built them.
        self._structures_built: dict[str, int] = {"bridges": 0, "tunnels": 0}

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def reset(self, scenario: Any, seed: int) -> dict[str, Any]:
        if not self.allow_preview:
            raise EnvironmentError_(
                "OpenTTD-Bench is a preview: the scenario set has not been exercised "
                "enough against OpenTTD for its numbers to be published as model "
                "scores.\n"
                "Pass allow_preview=true in environment_options to run it anyway.\n"
                "See benchmark/docs/openttd-setup.md for what is and is not established."
            )

        params = dict(getattr(scenario, "params", {}) or {})
        self._scenario = scenario
        self._days_per_turn = int(params.get("days_per_turn", 30))
        self._turn = 0
        self._done = False
        self._termination_reason = ""
        self._events = []
        self._seed = seed

        binary = discover_binary(self.options.get("binary"))
        if binary is None:
            raise EnvironmentError_(
                "no OpenTTD binary found. Run scripts/fetch_openttd.sh, or set "
                "OPENTTD_BINARY to a path."
            )


        work_dir = Path(
            self.options.get("work_dir")
            or f"/tmp/openttd-bench/{getattr(scenario, 'scenario_id', 'run')}-{seed}"
        )
        # A savegame supersedes the generator: the world is whatever the file
        # holds, and the turn counter comes with it rather than restarting at 0.
        resume_from = self.options.get("load_savegame") or getattr(
            scenario, "starting_savegame", None
        )
        self._work_dir = work_dir
        config = ServerConfig(
            binary=binary,
            work_dir=work_dir,
            load_savegame=Path(resume_from) if resume_from else None,
            # The seed is the whole world description. Everything else is
            # OpenTTD's "New Game" default.
            seed=seed,
            admin_password=str(self.options.get("admin_password", "openttd-bench")),
            admin_port=int(self.options.get("admin_port", 3977)),
            # Both ports are settable so two runs can go at once. Only the admin
            # port was, so a second run bound the same game port and died on a
            # launch error that said nothing about the first run.
            **(
                {"game_port": int(self.options["game_port"])}
                if "game_port" in self.options
                else {}
            ),
            gamescript_source=BRIDGE_SOURCE,
            gamescript_settings={"company_id": 0, "log_level": 2},
            # Pathfinder.Road and its dependencies, which the bridge imports.
            # Fetched by scripts/fetch_script_libraries.py rather than committed:
            # they are separately-licensed GPL v2 packages.
            script_library_source=Path(__file__).resolve().parents[2]
            / "openttd"
            / "game"
            / "library",
            # The seat AI founds the company the bridge acts as; see its info.nut.
            seat_ai_source=Path(__file__).resolve().parents[2]
            / "openttd"
            / "ai"
            / "openttd_bench_seat",
        )

        self._server = OpenTTDServer(config)
        self._server.start()

        self._client = AdminClient(
            port=config.admin_port,
            password=config.admin_password,
            client_version=f"OpenTTD-Bench/{PROTOCOL_VERSION}",
        )
        self._client.connect()
        self._client.subscribe(UpdateType.GAMESCRIPT, UpdateFrequency.AUTOMATIC)
        self._client.subscribe(UpdateType.COMPANY_ECONOMY, UpdateFrequency.MONTHLY)
        # A savegame written mid-episode was written while the clock was held, and
        # loads that way. Nothing below would ever finish in a paused game.
        self._release_the_clock()
        self._ensure_company(config)

        # The bridge announces itself once loaded; without that the first state
        # request would race the script's startup.
        self._await_bridge()
        # Before the first read, not after it: the opening terrain scan alone takes
        # six seconds, and every second of it is three days the agent is never told
        # about. The company already exists by now, so the seat AI -- which does
        # not run while paused -- has done its job.
        self._hold_the_clock()
        self._state = self._request_state()
        self._terrain = self._request_terrain()
        self._terrain_opening = list(self._terrain)
        self._terrain_is_stale = False
        self._remember_flow_baseline()
        return self.observe()

    def _ensure_company(self, config: ServerConfig, *, attempts: int = 6) -> None:
        """Make sure the company the bridge acts as actually exists.

        The seat AI is started by writing to the server's stdin, which races the
        game's own startup: the command is sometimes accepted and sometimes
        silently dropped. Rather than sleeping and hoping, check over rcon and
        re-issue until a company appears -- an episode played against a
        non-existent company fails every single build, which is a slow and
        confusing way to discover a setup problem.
        """
        assert self._client is not None
        for attempt in range(attempts):
            listing = self._client.rcon("companies")
            if any("Company Name" in line for line in listing):
                return
            self._client.rcon(f"start_ai {config.seat_ai_name}")
            time.sleep(1.0 + attempt)
        raise EnvironmentError_(
            f"no company exists after {attempts} attempts to start the seat AI "
            f"{config.seat_ai_name!r}. Without a company the GameScript bridge can read "
            "state but cannot build anything.\n"
            f"Server log:\n{self._server.read_log(lines=20) if self._server else ''}"
        )

    def _await_bridge(self, *, attempts: int = 6, timeout: float = 20.0) -> None:
        """Wait until the GameScript bridge answers.

        Implemented as ping/pong rather than by waiting for the bridge's "ready"
        announcement. The announcement is still useful as a log line, but relying
        on it makes startup depend on the script's re-announcement cadence, which
        is measured in game ticks and therefore in wall time that varies with game
        speed. Asking a question and waiting for the answer depends on nothing.
        """
        assert self._client is not None
        last_error = ""
        for attempt in range(attempts):
            try:
                self._send({"cmd": "ping"})
                self._collect("pong", timeout=timeout)
                return
            except EnvironmentError_ as error:
                last_error = str(error)
        log = self._server.read_log(lines=25) if self._server else ""
        raise EnvironmentError_(
            f"the OpenTTD-Bench GameScript did not answer a ping after {attempts} attempts "
            f"({last_error}).\nCheck that the script is installed in "
            f"{self._server.work_dir / 'game' if self._server else '?'} and that "
            "[game_scripts] in openttd.cfg names it exactly.\n"
            f"Server log:\n{log}"
        )

    # -- checkpointing ----------------------------------------------------

    def save_to(self, destination: "Path | str") -> "Path":
        """Write OpenTTD's own savegame for the current world to ``destination``.

        The game does the saving; this asks it to, then moves the file where the
        caller wants it. OpenTTD resolves a bare save name against its own
        directory layout, which differs by platform, so the result is located by
        search rather than assumed -- and a save that did not land is an error
        here rather than a missing file discovered on resume.
        """

        if self._client is None or self._server is None:
            raise EnvironmentError_("cannot save: no OpenTTD server is running")

        name = f"bench-turn-{self._turn:04d}"
        reply = self._client.rcon(f"save {name}")
        written = self._server.find_savegame(name)
        if written is None:
            raise EnvironmentError_(
                f"OpenTTD reported {reply!r} but no savegame named {name}.sav appeared "
                f"under {self._server.work_dir}. The episode cannot be checkpointed."
            )

        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(written), target)
        return target

    def capture_map(self, destination: "Path | str") -> "Path | None":
        """Save a picture of the whole map, as OpenTTD itself draws it.

        ``screenshot minimap`` is the only form that works here, and it is worth
        knowing why: the benchmark runs the dedicated server, which has no window
        and no viewport, so ``screenshot``, ``normal``, ``giant`` and ``world``
        all return quietly having drawn nothing. The minimap is rendered from the
        map rather than from the screen, so it does not need one. Measured against
        14.1: a 256x256 map comes back as a 256x256 PNG of about 4.5kB, one pixel
        per tile, and the server keeps answering afterwards.

        Returns ``None`` rather than raising if no picture appears. A missing
        frame costs a gap in a replay; it must never cost an episode.
        """
        if self._client is None or self._server is None:
            return None
        target = Path(destination)
        started = time.time()
        try:
            self._client.rcon("screenshot minimap", timeout=30.0)
            written = self._server.find_screenshot(since=started)
        except Exception:  # noqa: BLE001 - a picture is never worth an episode
            return None
        if written is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(written), str(target))
        # OpenTTD draws a minimap from the far edge inwards, so what it saves is a
        # mirror image: a station at [84, 204] lands at pixel [172, 203], and
        # 256 - 84 is 172. Every coordinate elsewhere in a run uses the other
        # convention, so the picture is turned back to match them.
        try:
            unmirror(target)
        except Exception:  # noqa: BLE001 - a mirrored frame beats no frame
            pass
        return target

    def checkpoint_state(self) -> dict[str, Any]:
        """The harness-side state that a savegame does not carry.

        OpenTTD restores the world; it knows nothing about which benchmark turn
        the world is at, or how long a turn is. Without this a resumed episode
        would replay from turn zero into a world already several turns old and
        report a horizon that does not exist.
        """
        return {
            "turn": self._turn,
            "date": self._date,
            "days_per_turn": self._days_per_turn,
            "seed": self._seed,
            "openttd_version": OPENTTD_PINNED_VERSION,
            # The savegame holds the world as it is, not as it was found. Without
            # the opening map, a resumed episode would measure its changes against
            # the world it resumed into and report that the agent had built
            # nothing.
            "opening_terrain": list(self._terrain_opening),
            # Without this a resumed episode measures its first turn's income and
            # costs from the start of whatever quarter it resumed into.
            "flow_baseline": self._quarter_reading,
        }

    def restore_turn(self, checkpoint: dict[str, Any]) -> None:
        """Adopt the turn position recorded alongside a savegame."""
        self._turn = int(checkpoint.get("turn", 0))
        self._days_per_turn = int(checkpoint.get("days_per_turn", self._days_per_turn))
        opening = checkpoint.get("opening_terrain")
        if opening:
            self._terrain_opening = [str(row) for row in opening]
        baseline = checkpoint.get("flow_baseline")
        if baseline:
            self._quarter_reading = dict(baseline)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._server is not None:
            self._server.stop()
            self._server = None

    def version_info(self) -> dict[str, str]:
        revision = str((self._client.server_info or {}).get("revision", "")) if self._client else ""
        return {
            "environment": self.name,
            "openttd_pinned_version": OPENTTD_PINNED_VERSION,
            "openttd_reported_revision": revision or "unknown",
            "protocol_version": PROTOCOL_VERSION,
            "maturity": "preview",
            # Nothing to record as unhonoured any more: the world is OpenTTD's
            # own default and the seed, so there is nothing for it to ignore.
            "world": "openttd-default",
            "bridge_digest": bridge_digest(),
        }

    # ==================================================================
    # The clock
    # ==================================================================

    def _hold_the_clock(self) -> None:
        """Stop simulated time until the harness asks for more of it.

        OpenTTD runs in real time, so without this a turn is thirty days plus
        however long the model took to reply -- measured across three runs at 34
        to 69 days for a turn that asked for 30. A slow model is handed more
        months to earn money in than a fast one, which lands squarely in the one
        number the benchmark reports.

        A GameScript keeps running while the game is paused, which is what makes
        this workable: the bridge still answers state requests and still executes
        actions. The seat AI does *not*, which is why the clock is only held once
        the company exists.
        """
        self._set_pause(True)

    def _release_the_clock(self) -> None:
        self._set_pause(False)

    def _set_pause(self, paused: bool) -> None:
        if self._client is None:
            return
        self._client.rcon("pause" if paused else "unpause")

    # ==================================================================
    # Bridge conversation
    # ==================================================================

    def _send(self, command: dict[str, Any]) -> None:
        if self._client is None:
            raise EnvironmentError_("not connected to an OpenTTD server")
        self._client.send_gamescript_chunked(dumps(command))

    def _collect(self, expected: str, *, timeout: float = 60.0) -> dict[str, Any]:
        """Read chunked GameScript output and reassemble one reply.

        Assembly happens inside the client's ``is_complete`` callback rather than
        after it returns, and that is not a style choice: ``collect_gamescript``
        only returns on its own when the socket falls quiet, so with the bridge
        announcing itself every second, every call would otherwise block for its
        full timeout. Turning a 50ms round trip into a 60s one made the whole
        environment look broken.
        """
        if self._client is None:
            raise EnvironmentError_("not connected to an OpenTTD server")

        chunks: dict[int, str] = {}
        seen = 0
        message: dict[str, Any] | None = None

        def assemble(payloads: list[str]) -> bool:
            nonlocal chunks, seen, message
            while seen < len(payloads):
                payload = payloads[seen]
                seen += 1
                try:
                    parsed = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if parsed.get("t") != "chunk":
                    continue
                total = int(parsed.get("n", 1))
                chunks[int(parsed.get("i", 0))] = str(parsed.get("d", ""))
                if len(chunks) < total:
                    continue
                assembled = "".join(chunks[index] for index in sorted(chunks))
                chunks = {}
                try:
                    candidate = json.loads(assembled)
                except json.JSONDecodeError as error:
                    raise EnvironmentError_(
                        f"the bridge sent malformed JSON: {error}"
                    ) from None
                if candidate.get("t") == expected:
                    message = candidate
                    return True
            return False

        self._client.collect_gamescript(timeout=timeout, is_complete=assemble)
        if message is None:
            raise EnvironmentError_(
                f"timed out after {timeout:.0f}s waiting for a {expected!r} reply from "
                "the bridge"
            )
        return message

    def _request_state(self) -> dict[str, Any]:
        self._send({"cmd": "state"})
        state = self._collect("state")
        if state.get("error"):
            raise EnvironmentError_(f"the bridge could not read game state: {state['error']}")
        failures = state.get("failures") or []
        if failures:
            # A partially extracted observation is worse than none: the agent would
            # plan against a world that is missing whichever section broke.
            raise EnvironmentError_(
                "the bridge failed to extract part of the game state, so the "
                "observation would be incomplete: " + "; ".join(str(f) for f in failures)
            )
        self._date = str(state.get("date", self._date))
        return state

    def _request_terrain(self) -> list[str]:
        """Fetch the terrain grid, one band of rows at a time.

        Paged because a 256x256 grid is far larger than one admin payload, and
        held on this side because a full scan measures 6.5s against a live server
        -- worth paying after the agent has built something, not every turn.
        """
        rows: dict[int, str] = {}
        height = None
        next_row = 0
        while height is None or next_row < height:
            self._send({"cmd": "terrain", "y0": next_row, "rows": TERRAIN_PAGE_ROWS})
            page = self._collect("terrain")
            height = int(page.get("height", 0))
            page_rows = page.get("rows") or []
            if not page_rows:
                break
            for offset, row in enumerate(page_rows):
                rows[int(page.get("y0", 0)) + offset] = str(row)
            next_row = int(page.get("y0", 0)) + len(page_rows)
        return [rows[index] for index in sorted(rows)]

    def _flow_this_turn(self, finance: dict[str, Any]) -> tuple[int, int]:
        """What this turn earned and spent, from figures OpenTTD keeps per quarter.

        ``GetQuarterlyIncome``/``Expenses`` for the current quarter are running
        totals *since the quarter began*, and a turn is a month. Published as
        ``revenue_last_turn`` and ``costs_last_turn`` they climbed for three turns
        and reset on the quarter, so the agent was told a month had cost £1,115
        when the month cost £374, and the charts drew a sawtooth that was the
        calendar rather than the company. Every reset in a 30-turn run landed
        exactly on a calendar quarter.

        The turn's own figure is the change since the last reading. Across a
        quarter boundary that is the part in the new quarter plus whatever the old
        one gained after the last reading, which the game also reports
        (``income_last_quarter`` is the quarter that just closed). Both terms are
        OpenTTD's own numbers; the only arithmetic here is the subtraction.
        """
        # Expenses are negative in OpenTTD's ledger; positive here, so profit is a
        # subtraction rather than an accidental doubling of the quarter's earnings.
        income_to_date = int(finance.get("income", 0) or 0)
        expenses_to_date = abs(int(finance.get("expenses", 0) or 0))
        month = int(self._date[5:7]) if len(self._date) >= 7 else 1
        quarter = (self._date[:4], (month - 1) // 3)

        previous = self._quarter_reading
        if previous is None:
            turn_income, turn_expenses = income_to_date, expenses_to_date
        elif list(previous["quarter"]) == list(quarter):
            turn_income = income_to_date - previous["income"]
            turn_expenses = expenses_to_date - previous["expenses"]
        else:
            closed_income = int(finance.get("income_last_quarter", 0) or 0)
            closed_expenses = abs(int(finance.get("expenses_last_quarter", 0) or 0))
            turn_income = income_to_date + (closed_income - previous["income"])
            turn_expenses = expenses_to_date + (closed_expenses - previous["expenses"])
        return max(0, turn_income), max(0, turn_expenses)

    def _remember_flow_baseline(self) -> None:
        """Freeze what the ledger reads now, as the mark the next turn counts from.

        Only ever called when a turn ends. The validator re-reads the observation
        after every accepted action, so a baseline that moved on each read would
        report the turn's costs once and zero for the rest of the turn.
        """
        finance = (self._state or {}).get("finance") or {}
        month = int(self._date[5:7]) if len(self._date) >= 7 else 1
        self._quarter_reading = {
            "quarter": (self._date[:4], (month - 1) // 3),
            "income": int(finance.get("income", 0) or 0),
            "expenses": abs(int(finance.get("expenses", 0) or 0)),
        }

    def _map_view(self, raw_map: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        """The map, as the ground near somewhere worth building plus what changed.

        A 256x256 grid is 65,536 characters, two thirds of the whole observation,
        and identical from one turn to the next. Sending it whole every turn spends
        most of the prompt restating a constant.

        What is sent instead is the ground within reach of the places a station can
        serve -- industries, towns, and the company's own stations and depots --
        because a station only collects from tiles inside its catchment, so no
        other tile is one the agent could usefully build on. The radius is
        OpenTTD's own :func:`GSStation.GetCoverageRadius`, plus one tile for the
        road or track that reaches the station.

        The ground *between* two places is deliberately not sent: ``ConnectRoad``
        hands routing to OpenTTD's pathfinder, which goes around, over or under
        whatever is in the way, so the agent never has to inspect it.
        """
        width = int(raw_map.get("width", 0))
        height = int(raw_map.get("height", 0))
        coverage = int(raw_map.get("station_coverage", DEFAULT_STATION_COVERAGE) or
                       DEFAULT_STATION_COVERAGE)
        radius = coverage + 1

        anchors: list[tuple[int, int]] = []
        names: list[str] = []
        for section in ("industries", "towns", "stations", "depots"):
            for entry in state.get(section) or []:
                tile = entry.get("tile")
                if not (isinstance(tile, (list, tuple)) and len(tile) == 2):
                    continue
                anchors.append((int(tile[0]), int(tile[1])))
                # A depot has no name and no id, so it is named by where it is --
                # which is also how an action refers to it.
                names.append(
                    str(entry.get("name") or f"your depot at [{tile[0]},{tile[1]}]")
                )

        return {
            "width": width,
            "height": height,
            "station_coverage": coverage,
            "terrain_radius": radius,
            "terrain": _terrain_windows(
                self._terrain, anchors, radius, width, height, names
            ),
            "terrain_changes": _terrain_changes(self._terrain_opening, self._terrain),
            "terrain_codes": dict(TERRAIN_CODE_TO_NAME),
        }

    # ==================================================================
    # Environment interface
    # ==================================================================

    def observe(self) -> dict[str, Any]:
        """The observation, in the benchmark's vocabulary rather than OpenTTD's.

        Translation happens here rather than in the bridge so that the prompt, the
        action schema and the metrics see exactly the same field names and cargo
        identifiers whichever environment produced them -- which is the whole point
        of the environment seam.
        """
        if self._state_is_stale:
            self._state = self._request_state()
            self._state_is_stale = False
        state = self._state
        finance = state.get("finance") or {}
        raw_map = state.get("map") or {}
        income, expenses = self._flow_this_turn(finance)

        return {
            "protocol_version": PROTOCOL_VERSION,
            "turn": self._turn,
            "turns_remaining": max(0, self._total_turns() - self._turn),
            "date": self._date,
            "days_per_turn": self._days_per_turn,
            "cash": int(finance.get("cash", 0) or 0),
            "loan": int(finance.get("loan", 0) or 0),
            "max_loan": int(finance.get("max_loan", 0) or 0),
            "company_value": int(finance.get("company_value", 0) or 0),
            "net_worth": int(finance.get("cash", 0) or 0) - int(finance.get("loan", 0) or 0),
            "revenue_last_turn": income,
            "costs_last_turn": expenses,
            "profit_last_turn": income - expenses,
            "map": self._map_view(raw_map, state),
            "goal": getattr(self._scenario, "goal", ""),
            "vehicles": [self._vehicle_view(v) for v in state.get("vehicles") or []],
            "stations": [self._station_view(s) for s in state.get("stations") or []],
            "depots": [self._depot_view(d) for d in state.get("depots") or []],
            "industries": [self._industry_view(i) for i in state.get("industries") or []],
            "towns": [self._town_view(t) for t in state.get("towns") or []],
            "competitors": list(state.get("competitors") or []),
            "available_engines": [self._engine_view(e) for e in state.get("engines") or []],
            "terrain_legend": dict(TERRAIN_CODE_TO_NAME),
            "recent_events": [event["message"] for event in self._events[-12:]],
        }

    @staticmethod
    def _vehicle_view(vehicle: dict[str, Any]) -> dict[str, Any]:
        cargo = cargo_map(vehicle.get("cargo"))
        carried = next(iter(cargo), "")
        return {
            "vehicle_id": vehicle.get("vehicle_id"),
            "name": vehicle.get("name", ""),
            "kind": vehicle_kind(vehicle.get("type", 1), carried),
            "engine_id": vehicle.get("engine"),
            "tile": vehicle.get("tile"),
            "age_years": round(float(vehicle.get("age_days", 0)) / 365.0, 3),
            "reliability": vehicle.get("reliability"),
            "max_speed": vehicle.get("max_speed"),
            "current_speed": vehicle.get("current_speed"),
            "profit_this_year": vehicle.get("profit_this_year"),
            "profit_last_year": vehicle.get("profit_last_year"),
            "in_depot": bool(vehicle.get("in_depot")),
            "stopped": bool(vehicle.get("stopped")),
            # Not `or 255`: RUNNING is 0, and a falsy zero would report every
            # moving vehicle as INVALID.
            "state": VEHICLE_STATES.get(int(vehicle.get("state", 255)), "UNKNOWN"),
            "cargo": cargo,
            "orders": vehicle.get("orders") or [],
        }

    @staticmethod
    def _station_view(station: dict[str, Any]) -> dict[str, Any]:
        kinds = [str(kind) for kind in station.get("kinds") or []]
        return {
            "station_id": station.get("station_id"),
            "name": station.get("name", ""),
            "tile": station.get("tile"),
            # A list, because OpenTTD merges adjacent stops into one station, so a
            # bus stop and a truck stop next to each other are one id with both
            # kinds. ``kind`` is the first, for the common single-kind case.
            "kinds": kinds,
            "kind": kinds[0] if kinds else "",
            "waiting": cargo_map(station.get("waiting")),
            # OpenTTD rates 0..255; the benchmark's vocabulary is 0..1 everywhere.
            "ratings": {
                cargo: round(int(value) / 255.0, 4)
                for cargo, value in cargo_map(station.get("ratings")).items()
            },
        }

    @staticmethod
    def _depot_view(depot: dict[str, Any]) -> dict[str, Any]:
        """A depot in the benchmark's vocabulary.

        A depot has no id, only a place: OpenTTD addresses depots by tile and has
        no separate identifier. It used to be published as ``depot_id`` holding
        the raw tile index, which read exactly like ``station_id`` -- a small
        counter -- and models duly guessed at it. Across five runs half of every
        refusal was "there is no depot with id 0", or an id one above a real one.

        ``kind`` is the vehicle kind the depot serves, which the semantic
        validator compares against the engine being bought.
        """
        mode = str(depot.get("mode", "ROAD"))
        return {
            "kind": MODE_TO_VEHICLE_KIND.get(mode, "TRUCK"),
            "mode": mode,
            "tile": depot.get("tile"),
        }

    @staticmethod
    def _town_view(town: dict[str, Any]) -> dict[str, Any]:
        """A town, with its cargo named the way everything else names cargo.

        Towns carry ``produces`` for the same reason industries do: they are
        where passengers and mail come from, and an agent planning a bus route
        needs to see the volume it would be carrying.
        """
        view = dict(town)
        view["produces"] = {
            cargo_id(label): value for label, value in (town.get("produces") or {}).items()
        }
        return view

    @staticmethod
    def _industry_view(industry: dict[str, Any]) -> dict[str, Any]:
        return {
            "industry_id": industry.get("industry_id"),
            "name": industry.get("name", ""),
            "tile": industry.get("tile"),
            "produces": {
                cargo_id(label): value
                for label, value in (industry.get("produces") or {}).items()
            },
            "accepts": [cargo_id(label) for label in industry.get("accepts") or []],
        }

    @staticmethod
    def _engine_view(engine: dict[str, Any]) -> dict[str, Any]:
        mode = str(engine.get("mode") or "ROAD")
        cargo = cargo_id(engine.get("cargo", ""))
        return {
            "engine_id": engine.get("engine_id"),
            "name": engine.get("name", ""),
            "mode": mode,
            # The semantic validator matches an engine's kind against the depot's,
            # so an engine without one crashes the turn rather than being checked.
            "kind": vehicle_kind_for_mode(mode, cargo),
            "cargo": cargo,
            "capacity": engine.get("capacity"),
            "max_speed": engine.get("max_speed"),
            "cost": engine.get("cost"),
            "running_cost": engine.get("running_cost"),
            "reliability": engine.get("reliability"),
        }

    def _resolve_ids(self, action: dict[str, Any]) -> dict[str, Any]:
        """Turn the benchmark's vocabulary into what the bridge builds with.

        An action names a depot by the tile it stands on, which is also how the
        bridge addresses it -- so this only has to move it onto the field the
        bridge reads.
        """
        resolved = dict(action)
        # Cargo travels in the benchmark's vocabulary and the bridge only knows
        # OpenTTD's, so an action naming GRAIN was refused with "no cargo called
        # 'GRAIN'" -- for a cargo the map was full of, under the game's own name.
        if "cargo" in resolved:
            resolved["cargo"] = cargo_label(str(resolved["cargo"]))

        depot_tile = resolved.pop("depot_tile", None)
        if depot_tile is not None and "tile" not in resolved:
            resolved["tile"] = list(depot_tile)
        return resolved

    def apply(self, action: dict[str, Any]) -> ActionOutcome:
        name = action.get("action", "")
        if name not in BRIDGE_ACTIONS:
            return ActionOutcome.rejected(
                f"the OpenTTD bridge does not yet implement {name!r}. "
                f"Implemented: {', '.join(sorted(BRIDGE_ACTIONS))}"
            )
        resolved = self._resolve_ids(action)
        # A tile with no depot on it reaches the bridge as an ordinary tile, and
        # the game refuses the purchase with a bare ERR_UNKNOWN -- which tells the
        # agent nothing about the one thing that was wrong.
        if action.get("depot_tile") is not None:
            owned = [list(depot["tile"]) for depot in self.observe().get("depots") or []
                     if depot.get("tile")]
            if list(action["depot_tile"]) not in owned:
                return ActionOutcome.rejected(
                    f"you have no depot at {list(action['depot_tile'])}. "
                    + (f"Your depots are at: {', '.join(str(tile) for tile in owned)}"
                       if owned else "You own no depots yet; build one first.")
                )
        self._send({"cmd": "actions", "batch": [resolved]})
        # Not the default 60s. A single legal action can take most of a minute:
        # ConnectRoad hands routing to OpenTTD's pathfinder, and a 306-tile route
        # between two industries on a default map measured 54.2s on a running
        # server. That left six seconds of headroom, and a 30-turn run duly died
        # on it -- reported as "the bridge stopped answering", which is a bad
        # description of the game doing exactly what it was asked to.
        reply = self._collect("results", timeout=ACTION_TIMEOUT)
        results = reply.get("results") or []
        if not results:
            return ActionOutcome.rejected("the bridge returned no result for this action")
        first = results[0]
        if first.get("ok"):
            # Only Terraform used to invalidate the map, so a station or depot
            # built during an episode never appeared on it -- three stations and a
            # depot in a measured run all still read FLAT, which is an invitation
            # to build on top of them. Rescanning costs 6.5s, so it is deferred to
            # the end of the turn rather than paid per action.
            if name in GROUND_CHANGING_ACTIONS:
                self._terrain_is_stale = True
            if name != "SkipTurn":
                self._state_is_stale = True
            created = first.get("created") or {}
            # The bridge reports a new depot as OpenTTD's tile index, because that
            # is what the game calls a depot. The agent names a depot by its tile,
            # so hand back the tile it just asked to build on -- the same place,
            # in the form it can act on, and read from the action rather than
            # unpacked from an index by arithmetic the game owns.
            if "depot_id" in created:
                created = {
                    key: value for key, value in created.items() if key != "depot_id"
                }
                if action.get("tile") is not None:
                    created["depot_tile"] = list(action["tile"])
            self._structures_built["bridges"] += int(created.get("bridges", 0) or 0)
            self._structures_built["tunnels"] += int(created.get("tunnels", 0) or 0)
            if name == "BuildBridge":
                self._structures_built["bridges"] += 1
            elif name == "BuildTunnel":
                self._structures_built["tunnels"] += 1
            outcome = ActionOutcome.accepted(**{str(k): v for k, v in created.items()})
            # An accepted action can still have fallen short of what was asked --
            # eight vehicles ordered, three affordable. The bridge says so; passing
            # that on is what keeps a partial success from reading as a full one.
            note = str(first.get("error") or "")
            return replace(outcome, reason=note) if note else outcome
        return ActionOutcome.rejected(str(first.get("error") or "the game rejected this action"))

    def advance(self) -> TurnReport:
        if self._done:
            return TurnReport(done=True, termination_reason=self._termination_reason)

        # Before the days run, not after: this is the mark the turn about to
        # happen is measured from. Taken afterwards, the snapshot the runner reads
        # straight after this call would count from itself and report nothing
        # earned and nothing spent, every turn.
        self._remember_flow_baseline()
        self._release_the_clock()
        self._send({"cmd": "advance", "days": self._days_per_turn})
        self._collect("advanced", timeout=300.0)
        self._hold_the_clock()
        self._turn += 1
        self._state = self._request_state()
        self._state_is_stale = False
        if self._terrain_is_stale:
            self._terrain = self._request_terrain()
            self._terrain_is_stale = False

        if self._turn >= self._total_turns():
            self._done = True
            self._termination_reason = "turn_limit"
        return TurnReport(
            events=[event["message"] for event in self._events],
            event_records=list(self._events),
            done=self._done,
            termination_reason=self._termination_reason,
        )

    def _total_turns(self) -> int:
        params = getattr(self._scenario, "params", {}) or {}
        return int(params.get("turns", 60))

    @property
    def turn_index(self) -> int:
        return self._turn

    @property
    def game_date(self) -> str:
        return self._date

    # -- snapshots consumed by the metric layer ---------------------------

    def financial_snapshot(self) -> dict[str, Any]:
        # Reads the ``finance`` block the bridge sends. It used to read these keys
        # off the top level, which silently reported every financial metric as
        # zero -- an episode looked like it earned and spent nothing at all.
        state = self._state.get("finance") or {}
        revenue = int(state.get("income", 0) or 0)
        # OpenTTD reports expenses as negative money. Taken at face value the
        # subtraction below turned an £803 cost into £803 of extra profit.
        costs = abs(int(state.get("expenses", 0) or 0))
        return {
            "cash": int(state.get("cash", 0) or 0),
            "loan": int(state.get("loan", 0) or 0),
            "company_value": int(state.get("company_value", 0) or 0),
            "net_worth": int(state.get("cash", 0) or 0) - int(state.get("loan", 0) or 0),
            "revenue": revenue,
            "costs": costs,
            "profit": revenue - costs,
            "revenue_total": revenue,
            "costs_total": costs,
            "interest_total": 0,
            # Recurring overheads, separated from one-off construction: OpenTTD
            # bills infrastructure monthly and vehicles annually, so both are
            # normalised to the month the metric layer compares against revenue.
            "maintenance_this_turn": int(
                (self._state.get("infrastructure") or {}).get("monthly_cost", 0) or 0
            ),
            "running_cost_this_turn": self._fleet_running_cost(),
        }

    def _fleet_running_cost(self) -> int:
        """Monthly running cost of the fleet, as OpenTTD bills it.

        Each vehicle reports its own yearly running cost
        (``GSVehicle.GetRunningCost``); this sums them and divides by twelve to
        match the month the metric layer compares against revenue.
        """
        yearly = sum(
            int(vehicle.get("running_cost", 0) or 0)
            for vehicle in self._state.get("vehicles") or []
        )
        return yearly // 12

    def logistics_snapshot(self) -> dict[str, Any]:
        """What the network moved, as the game reports it.

        Cargo and ratings used to be hardcoded ``{}`` and ``0`` here. That is
        worse than missing: sixteen logistics metrics rendered as zero in every
        report, indistinguishable from an agent that hauled nothing, and there
        was no way to tell the two apart from the outside.

        ``units_delivered`` is OpenTTD's *last month transported* summed over
        industries -- what was collected and taken away. The game keeps no
        cumulative per-episode total, so this is a rate rather than a running
        sum, and the metric layer is told as much by the name of the field it
        reads.
        """
        stations = self._state.get("stations") or []
        industries = self._state.get("industries") or []
        towns = self._state.get("towns") or []

        delivered: dict[str, int] = {}
        # Towns as well as industries: passengers and mail come from towns, and
        # counting only industries scored a model that ran a bus network for a
        # whole episode as having moved nothing at all.
        for source in (*industries, *towns):
            for cargo, block in (source.get("produces") or {}).items():
                if isinstance(block, dict):
                    moved = int(block.get("transported", 0) or 0)
                    if moved:
                        label = cargo_id(cargo)
                        delivered[label] = delivered.get(label, 0) + moved

        ratings: dict[str, float] = {}
        for station in stations:
            # OpenTTD rates 0..255. Every metric that reads this calls it a ratio,
            # and the observation already normalises, so normalise here too rather
            # than publish two different scales under one name.
            values = [float(value) / 255.0 for value in (station.get("ratings") or {}).values()]
            if values:
                ratings[str(station.get("station_id"))] = round(sum(values) / len(values), 4)

        vehicles = self._state.get("vehicles") or []
        called_at: set[int] = set()
        transfer_orders = 0
        routed = 0
        for vehicle in vehicles:
            stops = [
                int(order["station_id"])
                for order in (vehicle.get("orders") or [])
                if order.get("station_id") is not None and int(order["station_id"]) >= 0
            ]
            called_at.update(stops)
            transfer_orders += sum(
                1
                for order in (vehicle.get("orders") or [])
                if int(order.get("flags", 0) or 0) & ORDER_FLAG_TRANSFER
            )
            if len(set(stops)) >= 2:
                routed += 1

        return {
            "vehicles": len(vehicles),
            "idle_vehicles": sum(1 for vehicle in vehicles if vehicle.get("in_depot")),
            "station_ratings": ratings,
            "cargo_delivered": delivered,
            "units_delivered": sum(delivered.values()),
            "passengers_delivered": delivered.get("PASS", 0),
            "cargo_waiting": sum(
                int(amount)
                for station in stations
                for amount in (station.get("waiting") or {}).values()
            ),
            "vehicles_with_two_stops": routed,
            "transfer_orders": transfer_orders,
            "dead_end_stations": sum(
                1 for station in stations if int(station.get("station_id", -1)) not in called_at
            ),
            "towns_served": self._places_served(towns),
            "industries_connected": self._places_served(industries),
        }

    @staticmethod
    def _places_served(places: list[dict[str, Any]]) -> int:
        """Towns or industries the network actually collected from last month.

        OpenTTD keeps this figure itself, per place and per cargo, so this reads
        it rather than working out which stations sit within a catchment radius.
        A recomputed catchment is a second implementation of a rule the game
        already owns, and it counts a station built next to a town that nothing
        ever calls at as "served", which the game does not.
        """
        return sum(
            1
            for place in places
            if any(
                int(block.get("transported", 0) or 0) > 0
                for block in (place.get("produces") or {}).values()
                if isinstance(block, dict)
            )
        )

    def infrastructure_snapshot(self) -> dict[str, Any]:
        """What the company has built.

        Twenty-six metrics read this. It used to return two fields, so the other
        twenty-four rendered as zero in every report -- and a zero here reads as
        "the agent built nothing", which is a claim about the model rather than
        about the harness. Counts of road, rail, signals and canal come from
        OpenTTD itself; bridges and tunnels are tallied from the actions that
        built them, because the game exposes no count of either.
        """
        stations = self._state.get("stations") or []
        vehicles = self._state.get("vehicles") or []
        infrastructure = self._state.get("infrastructure") or {}

        by_kind: dict[str, int] = {}
        for station in stations:
            for kind in station.get("kinds") or []:
                by_kind[str(kind)] = by_kind.get(str(kind), 0) + 1

        engines_used = sorted({int(v["engine"]) for v in vehicles if v.get("engine") is not None})
        kinds_used = sorted(
            {
                vehicle_kind(v.get("type", 1), next(iter(cargo_map(v.get("cargo"))), ""))
                for v in vehicles
            }
        )

        return {
            "stations": len(stations),
            "station_names": [str(station.get("name", "")) for station in stations],
            "stations_by_kind": by_kind,
            "airports": by_kind.get("AIRPORT", 0),
            "docks": by_kind.get("DOCK", 0),
            "depots": len(self._state.get("depots") or []),
            "road_tiles": int(infrastructure.get("road_tiles", 0) or 0),
            "rail_tiles": int(infrastructure.get("rail_tiles", 0) or 0),
            "signals": int(infrastructure.get("signals", 0) or 0),
            "canal_tiles": int(infrastructure.get("canal_tiles", 0) or 0),
            "infrastructure_cost": int(infrastructure.get("monthly_cost", 0) or 0),
            "bridges": self._structures_built["bridges"],
            "tunnels": self._structures_built["tunnels"],
            "engine_ids_used": engines_used,
            "vehicle_kinds_used": kinds_used,
            "technology_gap": self._technology_gap(engines_used),
        }

    def _technology_gap(self, engines_used: list[int]) -> float:
        """Years between the fleet's engines and the newest one on sale.

        Design year is OpenTTD's own figure (``GSEngine.GetDesignDate``), so this
        is a subtraction rather than a ranking invented here. The first version
        ranked engines by position in the catalogue and reported 9.0 for an
        ordinary 1950 lorry, against a metric that normalised over 3.
        """
        design_year = {
            int(engine.get("engine_id", -1)): int(engine.get("design_year", 0) or 0)
            for engine in self._state.get("engines") or []
        }
        newest = max(design_year.values(), default=0)
        years = [newest - design_year[e] for e in engines_used if e in design_year]
        return round(sum(years) / len(years), 1) if years else 0.0
