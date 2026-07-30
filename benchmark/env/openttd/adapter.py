"""The real-OpenTTD environment adapter.

**Maturity: preview.** The reference simulator (``sim``) is the environment the
benchmark's determinism and reproducibility claims are made about. This adapter
exists so those claims can be checked against the real game, and so the
architecture's central promise -- that swapping the environment changes nothing
above :class:`~benchmark.env.base.Environment` -- is demonstrated rather than
asserted. What is verified today, and what is not, is stated in
``benchmark/docs/openttd-setup.md`` and summarised here:

*Verified against a real OpenTTD 14.1 build:* headless startup, the admin-port
handshake and protocol codec, ``rcon``, ``poll``, ping/pong, and the
configuration required to open the admin listener at all.

*Not yet verified end-to-end:* the GameScript bridge's state extraction and action
execution. The bridge is written and its protocol is defined, but a full closed
loop has not been exercised, so this adapter must not be used to produce
leaderboard results yet. It refuses to run rather than quietly producing numbers
that look comparable to ``sim`` results but are not.

The design is worth recording because it is the part that is genuinely hard in
vanilla OpenTTD. Only a **GameScript** can reach the admin port
(``GSAdmin.Send`` is game-script-only), and only something in a company's context
can build -- but ``GSCompanyMode`` gives a GameScript exactly that, and the
construction classes are available to game scripts as well as AIs. So one
GameScript is the whole bridge: no AI script, no second channel, no patched binary.
"""

from __future__ import annotations

import json
from typing import Any

from ...core.jsonio import dumps
from ...version import OPENTTD_PINNED_VERSION, PROTOCOL_VERSION
from ..base import ActionOutcome, Environment, EnvironmentError_, TurnReport
from .admin_client import AdminClient
from .admin_protocol import UpdateFrequency, UpdateType
from .process import OpenTTDServer, ServerConfig, discover_binary

#: Actions the GameScript bridge currently implements. Anything else is rejected
#: with an explanation rather than silently dropped, so a run against this
#: environment never reports an action as done when it was not.
BRIDGE_ACTIONS: frozenset[str] = frozenset(
    {"BuildRoad", "BuildRail", "TakeLoan", "RepayLoan", "RenameStation", "Demolish", "SkipTurn"}
)


class OpenTTDEnvironment(Environment):
    """Drives a headless OpenTTD server through the admin port."""

    name = "openttd"

    #: Set to True by a caller that accepts the preview limitations above. Without
    #: it, :meth:`reset` refuses, because producing leaderboard numbers from an
    #: unverified loop would undermine every comparison in the report.
    allow_preview: bool = False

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
        self._events: list[dict[str, Any]] = []
        self._done = False
        self._termination_reason = ""

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def reset(self, scenario: Any, seed: int) -> dict[str, Any]:
        if not self.allow_preview:
            raise EnvironmentError_(
                "The 'openttd' environment is a preview: its GameScript bridge has not been "
                "verified end-to-end, so results from it are not comparable with 'sim' "
                "results and must not be published.\n"
                "Pass allow_preview=true in the provider/environment options to use it for "
                "development, or use environment 'sim' for measurement.\n"
                "See benchmark/docs/openttd-setup.md for what is and is not verified."
            )

        params = dict(getattr(scenario, "params", {}) or {})
        self._scenario = scenario
        self._days_per_turn = int(params.get("days_per_turn", 30))
        self._turn = 0
        self._done = False
        self._termination_reason = ""
        self._events = []

        binary = discover_binary(self.options.get("binary"))
        if binary is None:
            raise EnvironmentError_(
                "no OpenTTD binary found. Run scripts/fetch_openttd.sh, or set "
                "OPENTTD_BINARY to a path."
            )

        from pathlib import Path

        work_dir = Path(
            self.options.get("work_dir")
            or f"/tmp/openttd-bench/{getattr(scenario, 'scenario_id', 'run')}-{seed}"
        )
        config = ServerConfig(
            binary=binary,
            work_dir=work_dir,
            seed=seed,
            start_year=int(params.get("start_year", 1950)),
            map_size_x=int(params.get("openttd_map_size_x", 8)),
            map_size_y=int(params.get("openttd_map_size_y", 8)),
            ai_opponents=int(params.get("competitors", 0)),
            admin_password=str(self.options.get("admin_password", "openttd-bench")),
            admin_port=int(self.options.get("admin_port", 3977)),
            gamescript_source=Path(__file__).resolve().parents[2]
            / "openttd"
            / "game"
            / "openttd_bench",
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

        # The bridge announces itself once loaded; without that the first state
        # request would race the script's startup.
        self._await_bridge()
        self._state = self._request_state()
        return self.observe()

    def _await_bridge(self, *, timeout: float = 60.0) -> None:
        assert self._client is not None
        payloads = self._client.collect_gamescript(
            timeout=timeout, is_complete=lambda seen: any('"ready"' in item for item in seen)
        )
        if not any('"ready"' in item for item in payloads):
            log = self._server.read_log(lines=20) if self._server else ""
            raise EnvironmentError_(
                "the OpenTTD-Bench GameScript did not report ready. Check that the script is "
                f"installed in {self._server.work_dir / 'game' if self._server else '?'} and "
                f"that a GameScript is enabled.\nServer log:\n{log}"
            )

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
        }

    # ==================================================================
    # Bridge conversation
    # ==================================================================

    def _send(self, command: dict[str, Any]) -> None:
        if self._client is None:
            raise EnvironmentError_("not connected to an OpenTTD server")
        self._client.send_gamescript_chunked(dumps(command))

    def _collect(self, expected: str, *, timeout: float = 60.0) -> dict[str, Any]:
        """Read chunked GameScript output and reassemble one reply."""
        if self._client is None:
            raise EnvironmentError_("not connected to an OpenTTD server")

        chunks: dict[int, str] = {}
        total: int | None = None
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            packets = self._client.collect_gamescript(timeout=deadline - time.monotonic())
            for payload in packets:
                try:
                    parsed = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if parsed.get("t") != "chunk":
                    continue
                total = int(parsed.get("n", 1))
                chunks[int(parsed.get("i", 0))] = str(parsed.get("d", ""))
                if total is not None and len(chunks) >= total:
                    assembled = "".join(chunks[index] for index in sorted(chunks))
                    try:
                        message = json.loads(assembled)
                    except json.JSONDecodeError as error:
                        raise EnvironmentError_(
                            f"the bridge sent malformed JSON: {error}"
                        ) from None
                    if message.get("t") == expected:
                        return message
                    chunks, total = {}, None
        raise EnvironmentError_(f"timed out waiting for a {expected!r} reply from the bridge")

    def _request_state(self) -> dict[str, Any]:
        self._send({"cmd": "state"})
        state = self._collect("state")
        if state.get("error"):
            raise EnvironmentError_(f"the bridge could not read game state: {state['error']}")
        self._date = str(state.get("date", self._date))
        return state

    # ==================================================================
    # Environment interface
    # ==================================================================

    def observe(self) -> dict[str, Any]:
        state = dict(self._state)
        state.update(
            {
                "protocol_version": PROTOCOL_VERSION,
                "turn": self._turn,
                "turns_remaining": max(0, self._total_turns() - self._turn),
                "days_per_turn": self._days_per_turn,
                "goal": getattr(self._scenario, "goal", ""),
                "recent_events": [event["message"] for event in self._events[-12:]],
            }
        )
        return state

    def apply(self, action: dict[str, Any]) -> ActionOutcome:
        name = action.get("action", "")
        if name not in BRIDGE_ACTIONS:
            return ActionOutcome.rejected(
                f"the OpenTTD bridge does not yet implement {name!r}. "
                f"Implemented: {', '.join(sorted(BRIDGE_ACTIONS))}"
            )
        self._send({"cmd": "actions", "batch": [action]})
        reply = self._collect("results")
        results = reply.get("results") or []
        if not results:
            return ActionOutcome.rejected("the bridge returned no result for this action")
        first = results[0]
        if first.get("ok"):
            return ActionOutcome.accepted()
        return ActionOutcome.rejected(str(first.get("error") or "the game rejected this action"))

    def advance(self) -> TurnReport:
        if self._done:
            return TurnReport(done=True, termination_reason=self._termination_reason)

        self._send({"cmd": "advance", "days": self._days_per_turn})
        self._collect("advanced", timeout=300.0)
        self._turn += 1
        self._state = self._request_state()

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

    # -- snapshot ----------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Checkpoint via OpenTTD's own savegame.

        Not implemented: a faithful checkpoint has to include the savegame, and a
        savegame is not portable across builds -- which is the same reason this
        environment cannot carry the benchmark's bit-for-bit reproducibility claim.
        Raising is the honest answer; returning a partial snapshot would let resume
        silently produce a blend of two episodes.
        """
        raise EnvironmentError_(
            "checkpointing the openttd environment is not implemented; run it without "
            "resume, or use the 'sim' environment for resumable runs"
        )

    def restore(self, snapshot: dict[str, Any]) -> None:
        raise EnvironmentError_("restoring the openttd environment is not implemented")

    @property
    def turn_index(self) -> int:
        return self._turn

    @property
    def game_date(self) -> str:
        return self._date

    # -- snapshots consumed by the metric layer ---------------------------

    def financial_snapshot(self) -> dict[str, Any]:
        state = self._state
        revenue = int(state.get("income", 0) or 0)
        costs = int(state.get("expenses", 0) or 0)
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
        }

    def logistics_snapshot(self) -> dict[str, Any]:
        return {
            "vehicles": len(self._state.get("vehicles") or []),
            "idle_vehicles": sum(
                1 for vehicle in self._state.get("vehicles") or [] if vehicle.get("in_depot")
            ),
            "station_ratings": {},
            "cargo_delivered": {},
            "units_delivered": 0,
        }

    def infrastructure_snapshot(self) -> dict[str, Any]:
        return {
            "stations": len(self._state.get("stations") or []),
            "station_names": [
                str(station.get("name", "")) for station in self._state.get("stations") or []
            ],
        }
