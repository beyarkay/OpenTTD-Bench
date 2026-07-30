"""A blocking admin-port client for a headless OpenTTD server.

Blocking rather than async on purpose: the benchmark's loop is strictly
turn-by-turn (send a command, wait for the answer, advance), so an event loop would
add machinery without removing any waiting. Standard-library sockets only.
"""

from __future__ import annotations

import socket
import struct
import time
from typing import Callable, Iterator

from .admin_protocol import (
    DEFAULT_ADMIN_PORT,
    HEADER_SIZE,
    LENGTH_FIELD_SIZE,
    MAX_GAMESCRIPT_JSON,
    Packet,
    PacketType,
    ProtocolError,
    UpdateFrequency,
    UpdateType,
    decode,
    error_name,
    gamescript_packet,
    join_packet,
    ping_packet,
    poll_packet,
    quit_packet,
    rcon_packet,
    update_frequency_packet,
)


class AdminConnectionError(RuntimeError):
    """Raised when the admin connection cannot be established or is lost."""


class AdminClient:
    """Speaks the admin protocol to one OpenTTD server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_ADMIN_PORT,
        *,
        password: str,
        client_name: str = "OpenTTD-Bench",
        client_version: str = "0.1.0",
        timeout: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.password = password
        self.client_name = client_name
        self.client_version = client_version
        self.timeout = timeout
        self._socket: socket.socket | None = None
        self._buffer = bytearray()
        #: Populated from SERVER_WELCOME once connected.
        self.server_info: dict[str, object] = {}
        self.protocol_version: int | None = None

    # -- connection --------------------------------------------------------

    def connect(self, *, retries: int = 30, delay: float = 1.0) -> None:
        """Connect and complete the JOIN handshake.

        Retries the TCP connect because a freshly spawned server needs a moment to
        generate its map and open the port; the *handshake* is not retried, since a
        rejected password will be rejected again.
        """
        last: OSError | None = None
        for _ in range(max(1, retries)):
            try:
                self._socket = socket.create_connection((self.host, self.port), timeout=self.timeout)
                break
            except OSError as error:
                last = error
                time.sleep(delay)
        else:
            raise AdminConnectionError(
                f"could not reach the admin port at {self.host}:{self.port} "
                f"after {retries} attempts: {last}"
            )

        self._socket.settimeout(self.timeout)
        self._send(join_packet(self.password, self.client_name, self.client_version))

        # The server answers with PROTOCOL immediately followed by WELCOME.
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            packet = self.receive(timeout=deadline - time.monotonic())
            if packet is None:
                continue
            if packet.type == PacketType.SERVER_ERROR:
                code = int(packet.fields.get("error", 0))
                raise AdminConnectionError(
                    f"the server rejected the admin connection: {error_name(code)}"
                    + (
                        " (check that server_admin_password is set and matches)"
                        if error_name(code) in ("wrong_password", "not_authorized")
                        else ""
                    )
                )
            if packet.type == PacketType.SERVER_PROTOCOL:
                self.protocol_version = int(packet.fields.get("version", 0))
            elif packet.type == PacketType.SERVER_WELCOME:
                self.server_info = dict(packet.fields)
                return
        raise AdminConnectionError("timed out waiting for the admin welcome packet")

    def close(self) -> None:
        if self._socket is None:
            return
        try:
            self._send(quit_packet())
        except Exception:
            # Saying goodbye is a courtesy; failing to is not worth an exception
            # during teardown.
            pass
        try:
            self._socket.close()
        finally:
            self._socket = None
            self._buffer.clear()

    def __enter__(self) -> "AdminClient":
        self.connect()
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    @property
    def connected(self) -> bool:
        return self._socket is not None

    # -- transport ---------------------------------------------------------

    def _send(self, data: bytes) -> None:
        if self._socket is None:
            raise AdminConnectionError("not connected")
        try:
            self._socket.sendall(data)
        except OSError as error:
            raise AdminConnectionError(f"failed to send to the admin port: {error}") from None

    def receive(self, *, timeout: float | None = None) -> Packet | None:
        """Read one packet, or ``None`` on timeout.

        Reassembles from a buffer because TCP gives no message boundaries: a single
        ``recv`` can return half a packet or three of them.
        """
        if self._socket is None:
            raise AdminConnectionError("not connected")
        effective = self.timeout if timeout is None else max(0.01, timeout)
        self._socket.settimeout(effective)

        while True:
            packet = self._take_packet()
            if packet is not None:
                return packet
            try:
                chunk = self._socket.recv(65536)
            except socket.timeout:
                return None
            except OSError as error:
                raise AdminConnectionError(f"admin connection lost: {error}") from None
            if not chunk:
                raise AdminConnectionError("the server closed the admin connection")
            self._buffer += chunk

    def _take_packet(self) -> Packet | None:
        """Pull one complete packet out of the buffer, if there is one."""
        if len(self._buffer) < LENGTH_FIELD_SIZE:
            return None
        (length,) = struct.unpack_from("<H", self._buffer, 0)
        if length < HEADER_SIZE:
            raise ProtocolError(f"packet claims a length of {length}, below the {HEADER_SIZE}-byte header")
        if len(self._buffer) < length:
            return None
        packet_type = self._buffer[LENGTH_FIELD_SIZE]
        payload = bytes(self._buffer[HEADER_SIZE:length])
        del self._buffer[:length]
        return decode(packet_type, payload)

    # -- operations --------------------------------------------------------

    def subscribe(self, update: UpdateType, frequency: UpdateFrequency) -> None:
        """Ask for an update type at a frequency.

        The server does not acknowledge this, but *does* disconnect on an
        unsupported pairing -- so pair values against the ``frequencies`` map from
        the PROTOCOL packet rather than guessing.
        """
        self._send(update_frequency_packet(update, frequency))

    def poll(self, update: UpdateType, extra: int | None = None) -> None:
        from .admin_protocol import POLL_ALL

        self._send(poll_packet(update, POLL_ALL if extra is None else extra))

    def rcon(self, command: str, *, timeout: float | None = None) -> list[str]:
        """Run a console command and collect its output.

        Returns when ``RCON_END`` arrives. Content-related commands are documented
        as answering asynchronously, so their output may appear after this returns;
        the benchmark only uses rcon for synchronous commands.
        """
        self._send(rcon_packet(command))
        deadline = time.monotonic() + (timeout or self.timeout)
        lines: list[str] = []
        while time.monotonic() < deadline:
            packet = self.receive(timeout=deadline - time.monotonic())
            if packet is None:
                break
            if packet.type == PacketType.SERVER_RCON:
                lines.append(str(packet.fields.get("result", "")))
            elif packet.type == PacketType.SERVER_RCON_END:
                return lines
            elif packet.type == PacketType.SERVER_ERROR:
                raise AdminConnectionError(
                    f"rcon {command!r} failed: {error_name(int(packet.fields.get('error', 0)))}"
                )
        return lines

    def send_gamescript(self, json_text: str) -> None:
        """Deliver JSON to the running GameScript."""
        self._send(gamescript_packet(json_text))

    def send_gamescript_chunked(self, json_text: str, *, chunk_size: int | None = None) -> int:
        """Send a payload larger than one packet, as numbered chunks.

        OpenTTD caps a single admin-to-GameScript JSON payload at 1450 bytes, so a
        batch of actions has to be split. The GameScript reassembles by index; see
        ``benchmark/openttd/game/openttd_bench/main.nut``.
        """
        limit = chunk_size or (MAX_GAMESCRIPT_JSON - 120)
        chunks = [json_text[index : index + limit] for index in range(0, len(json_text), limit)] or [""]
        for index, chunk in enumerate(chunks):
            escaped = chunk.replace("\\", "\\\\").replace('"', '\\"')
            self.send_gamescript(
                f'{{"t":"chunk","i":{index},"n":{len(chunks)},"d":"{escaped}"}}'
            )
        return len(chunks)

    def ping(self, token: int = 1, *, timeout: float | None = None) -> bool:
        """Round-trip a ping. Useful as a liveness check between turns."""
        self._send(ping_packet(token))
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            packet = self.receive(timeout=deadline - time.monotonic())
            if packet is None:
                break
            if packet.type == PacketType.SERVER_PONG and packet.fields.get("token") == token:
                return True
        return False

    def drain(self, *, timeout: float = 0.2) -> list[Packet]:
        """Collect whatever has already arrived, without waiting for more."""
        packets: list[Packet] = []
        while True:
            packet = self.receive(timeout=timeout)
            if packet is None:
                return packets
            packets.append(packet)

    def collect_gamescript(
        self, *, timeout: float = 30.0, is_complete: Callable[[list[str]], bool] | None = None
    ) -> list[str]:
        """Collect GameScript JSON payloads until ``is_complete`` or timeout."""
        deadline = time.monotonic() + timeout
        payloads: list[str] = []
        while time.monotonic() < deadline:
            packet = self.receive(timeout=deadline - time.monotonic())
            if packet is None:
                break
            if packet.type == PacketType.SERVER_GAMESCRIPT:
                payloads.append(str(packet.fields.get("json", "")))
                if is_complete and is_complete(payloads):
                    return payloads
            elif packet.type == PacketType.SERVER_SHUTDOWN:
                raise AdminConnectionError("the server shut down while awaiting GameScript output")
        return payloads

    def packets(self, *, timeout: float = 1.0) -> Iterator[Packet]:
        """Iterate packets until a timeout elapses with nothing arriving."""
        while True:
            packet = self.receive(timeout=timeout)
            if packet is None:
                return
            yield packet
