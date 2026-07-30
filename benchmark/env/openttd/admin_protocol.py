"""OpenTTD admin-port wire protocol.

Implements the framing and the packet types the benchmark needs, against the
protocol documented in ``docs/admin_network.md`` in the OpenTTD distribution and
the layouts in ``src/network/core/tcp_admin.h`` and ``src/network/network_admin.cpp``.

Framing: ``uint16 length`` (little-endian, and it *includes* the two length bytes
and the type byte), then ``uint8 type``, then the payload. Integers are
little-endian; strings are NUL-terminated UTF-8.

Pinned against OpenTTD 14.1. The admin protocol's documented compatibility rule is
that fields are appended, never removed, so unknown trailing bytes are ignored and
unknown packet types are skipped rather than treated as errors.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

#: Framing constants.
LENGTH_FIELD_SIZE = 2
TYPE_FIELD_SIZE = 1
HEADER_SIZE = LENGTH_FIELD_SIZE + TYPE_FIELD_SIZE

#: The server closes a connection whose packet exceeds this.
MAX_PACKET_SIZE = 32767

#: Cap on JSON the admin may send to a GameScript in one packet.
MAX_GAMESCRIPT_JSON = 1450

#: Default admin port.
DEFAULT_ADMIN_PORT = 3977


class PacketType(IntEnum):
    """Admin packet types. Server packets are >= 100."""

    ADMIN_JOIN = 0
    ADMIN_QUIT = 1
    ADMIN_UPDATE_FREQUENCY = 2
    ADMIN_POLL = 3
    ADMIN_CHAT = 4
    ADMIN_RCON = 5
    ADMIN_GAMESCRIPT = 6
    ADMIN_PING = 7
    ADMIN_EXTERNAL_CHAT = 8

    SERVER_FULL = 100
    SERVER_BANNED = 101
    SERVER_ERROR = 102
    SERVER_PROTOCOL = 103
    SERVER_WELCOME = 104
    SERVER_NEWGAME = 105
    SERVER_SHUTDOWN = 106
    SERVER_DATE = 107
    SERVER_CLIENT_JOIN = 108
    SERVER_CLIENT_INFO = 109
    SERVER_CLIENT_UPDATE = 110
    SERVER_CLIENT_QUIT = 111
    SERVER_CLIENT_ERROR = 112
    SERVER_COMPANY_NEW = 113
    SERVER_COMPANY_INFO = 114
    SERVER_COMPANY_UPDATE = 115
    SERVER_COMPANY_REMOVE = 116
    SERVER_COMPANY_ECONOMY = 117
    SERVER_COMPANY_STATS = 118
    SERVER_CHAT = 119
    SERVER_RCON = 120
    SERVER_CONSOLE = 121
    SERVER_CMD_NAMES = 122
    SERVER_CMD_LOGGING_OLD = 123
    SERVER_GAMESCRIPT = 124
    SERVER_RCON_END = 125
    SERVER_PONG = 126
    SERVER_CMD_LOGGING = 127


class UpdateType(IntEnum):
    """Things the admin can subscribe to or poll."""

    DATE = 0
    CLIENT_INFO = 1
    COMPANY_INFO = 2
    COMPANY_ECONOMY = 3
    COMPANY_STATS = 4
    CHAT = 5
    CONSOLE = 6
    CMD_NAMES = 7
    CMD_LOGGING = 8
    GAMESCRIPT = 9


class UpdateFrequency(IntEnum):
    """How often the server should push an update type."""

    POLL = 0x01
    DAILY = 0x02
    WEEKLY = 0x04
    MONTHLY = 0x08
    QUARTERLY = 0x10
    ANNUALLY = 0x20
    AUTOMATIC = 0x40


#: Sentinel meaning "all clients"/"all companies" in a poll.
POLL_ALL = 0xFFFFFFFF


class ProtocolError(RuntimeError):
    """Raised when bytes on the wire do not match the protocol."""


# ==========================================================================
# Encoding
# ==========================================================================


class PacketWriter:
    """Builds one admin packet."""

    def __init__(self, packet_type: PacketType) -> None:
        self._type = packet_type
        self._payload = bytearray()

    def uint8(self, value: int) -> "PacketWriter":
        self._payload += struct.pack("<B", value & 0xFF)
        return self

    def uint16(self, value: int) -> "PacketWriter":
        self._payload += struct.pack("<H", value & 0xFFFF)
        return self

    def uint32(self, value: int) -> "PacketWriter":
        self._payload += struct.pack("<I", value & 0xFFFFFFFF)
        return self

    def uint64(self, value: int) -> "PacketWriter":
        self._payload += struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF)
        return self

    def boolean(self, value: bool) -> "PacketWriter":
        return self.uint8(1 if value else 0)

    def string(self, value: str) -> "PacketWriter":
        """A NUL-terminated UTF-8 string.

        Embedded NULs are stripped rather than raising: they can only arrive from
        model-authored text (a station name), and silently truncating the wire
        format there would be a far more confusing failure than dropping a byte.
        """
        self._payload += value.replace("\x00", "").encode("utf-8") + b"\x00"
        return self

    def to_bytes(self) -> bytes:
        total = HEADER_SIZE + len(self._payload)
        if total > MAX_PACKET_SIZE:
            raise ProtocolError(
                f"{self._type.name} packet is {total} bytes, over the {MAX_PACKET_SIZE}-byte limit"
            )
        return struct.pack("<HB", total, int(self._type)) + bytes(self._payload)


def join_packet(password: str, name: str, version: str) -> bytes:
    """``ADMIN_JOIN``: password, client name, client version."""
    if not name or not version:
        raise ProtocolError("ADMIN_JOIN requires a non-empty name and version")
    return PacketWriter(PacketType.ADMIN_JOIN).string(password).string(name).string(version).to_bytes()


def quit_packet() -> bytes:
    return PacketWriter(PacketType.ADMIN_QUIT).to_bytes()


def update_frequency_packet(update: UpdateType, frequency: UpdateFrequency) -> bytes:
    """``ADMIN_UPDATE_FREQUENCY``: both fields are uint16 here."""
    return (
        PacketWriter(PacketType.ADMIN_UPDATE_FREQUENCY)
        .uint16(int(update))
        .uint16(int(frequency))
        .to_bytes()
    )


def poll_packet(update: UpdateType, extra: int = POLL_ALL) -> bytes:
    """``ADMIN_POLL``: uint8 update type, then a uint32 parameter.

    The width difference from ``UPDATE_FREQUENCY`` is real and documented, not a
    mistake -- sending a uint16 here disconnects the admin as an illegal packet.
    """
    return PacketWriter(PacketType.ADMIN_POLL).uint8(int(update)).uint32(extra).to_bytes()


def rcon_packet(command: str) -> bytes:
    return PacketWriter(PacketType.ADMIN_RCON).string(command).to_bytes()


def gamescript_packet(json_text: str) -> bytes:
    """``ADMIN_GAMESCRIPT``: JSON delivered to the GameScript as an event."""
    encoded = json_text.encode("utf-8")
    if len(encoded) > MAX_GAMESCRIPT_JSON:
        raise ProtocolError(
            f"GameScript JSON is {len(encoded)} bytes, over OpenTTD's "
            f"{MAX_GAMESCRIPT_JSON}-byte limit; send it in chunks"
        )
    return PacketWriter(PacketType.ADMIN_GAMESCRIPT).string(json_text).to_bytes()


def ping_packet(token: int) -> bytes:
    return PacketWriter(PacketType.ADMIN_PING).uint32(token).to_bytes()


# ==========================================================================
# Decoding
# ==========================================================================


class PacketReader:
    """Reads fields out of one packet's payload."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0

    @property
    def remaining(self) -> int:
        return len(self._payload) - self._offset

    def _take(self, count: int) -> bytes:
        if self.remaining < count:
            raise ProtocolError(
                f"packet truncated: wanted {count} bytes, {self.remaining} remain"
            )
        chunk = self._payload[self._offset : self._offset + count]
        self._offset += count
        return chunk

    def uint8(self) -> int:
        return struct.unpack("<B", self._take(1))[0]

    def uint16(self) -> int:
        return struct.unpack("<H", self._take(2))[0]

    def uint32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def uint64(self) -> int:
        return struct.unpack("<Q", self._take(8))[0]

    def int64(self) -> int:
        return struct.unpack("<q", self._take(8))[0]

    def boolean(self) -> bool:
        return self.uint8() != 0

    def string(self) -> str:
        end = self._payload.find(b"\x00", self._offset)
        if end == -1:
            raise ProtocolError("unterminated string in packet")
        raw = self._payload[self._offset : end]
        self._offset = end + 1
        return raw.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class Packet:
    """A decoded packet: its type and its parsed fields."""

    type: PacketType | int
    fields: dict[str, Any]
    raw: bytes = b""

    @property
    def type_name(self) -> str:
        return self.type.name if isinstance(self.type, PacketType) else f"UNKNOWN_{self.type}"


def decode(packet_type: int, payload: bytes) -> Packet:
    """Decode a packet payload into named fields.

    Unknown or unhandled types decode to an empty field dict rather than raising:
    the protocol explicitly reserves the right to add packets, and a benchmark run
    must not die because a future OpenTTD sent something new.
    """
    try:
        known = PacketType(packet_type)
    except ValueError:
        return Packet(type=packet_type, fields={}, raw=payload)

    reader = PacketReader(payload)
    try:
        fields = _DECODERS.get(known, lambda _: {})(reader)
    except ProtocolError:
        # A field layout we misread is worth surfacing as raw bytes rather than
        # aborting the run; the caller can log it.
        fields = {"_undecoded": True}
    return Packet(type=known, fields=fields, raw=payload)


def _decode_protocol(reader: PacketReader) -> dict[str, Any]:
    version = reader.uint8()
    frequencies: dict[int, int] = {}
    while reader.remaining and reader.boolean():
        update = reader.uint16()
        frequencies[update] = reader.uint16()
    return {"version": version, "frequencies": frequencies}


def _decode_welcome(reader: PacketReader) -> dict[str, Any]:
    return {
        "server_name": reader.string(),
        "revision": reader.string(),
        "dedicated": reader.boolean(),
        "map_name": reader.string(),  # always empty in modern versions
        "generation_seed": reader.uint32(),
        "landscape": reader.uint8(),
        "start_date": reader.uint32(),
        "map_width": reader.uint16(),
        "map_height": reader.uint16(),
    }


def _decode_company_economy(reader: PacketReader) -> dict[str, Any]:
    return {
        "company_id": reader.uint8(),
        "money": reader.int64(),
        "loan": reader.uint64(),
        "income": reader.int64(),
        "delivered_cargo_this_quarter": reader.uint16(),
    }


def _decode_company_stats(reader: PacketReader) -> dict[str, Any]:
    company_id = reader.uint8()
    vehicles = {
        name: reader.uint16() for name in ("train", "lorry", "bus", "plane", "ship")
    }
    stations = {
        name: reader.uint16() for name in ("train", "lorry", "bus", "plane", "ship")
    }
    return {"company_id": company_id, "vehicles": vehicles, "stations": stations}


_DECODERS: dict[PacketType, Any] = {
    PacketType.SERVER_PROTOCOL: _decode_protocol,
    PacketType.SERVER_WELCOME: _decode_welcome,
    PacketType.SERVER_ERROR: lambda reader: {"error": reader.uint8()},
    PacketType.SERVER_DATE: lambda reader: {"date": reader.uint32()},
    PacketType.SERVER_RCON: lambda reader: {"colour": reader.uint16(), "result": reader.string()},
    PacketType.SERVER_RCON_END: lambda reader: {"command": reader.string()},
    PacketType.SERVER_CONSOLE: lambda reader: {"origin": reader.string(), "text": reader.string()},
    PacketType.SERVER_GAMESCRIPT: lambda reader: {"json": reader.string()},
    PacketType.SERVER_PONG: lambda reader: {"token": reader.uint32()},
    PacketType.SERVER_COMPANY_ECONOMY: _decode_company_economy,
    PacketType.SERVER_COMPANY_STATS: _decode_company_stats,
    PacketType.SERVER_COMPANY_REMOVE: lambda reader: {
        "company_id": reader.uint8(),
        "reason": reader.uint8(),
    },
}


#: Server error codes worth naming; the rest are reported numerically.
ERROR_NAMES: dict[int, str] = {
    0: "general",
    1: "desync",
    2: "saving_map",
    3: "connection_lost",
    4: "illegal_packet",
    5: "newgrf_mismatch",
    6: "not_authorized",
    7: "not_expected",
    8: "wrong_revision",
    9: "name_in_use",
    10: "wrong_password",
    11: "company_mismatch",
    12: "kicked",
    13: "cheater",
    14: "full",
    15: "too_many_commands",
    16: "timeout_password",
    17: "timeout_computer",
    18: "timeout_map",
    19: "timeout_join",
    20: "invalid_client_name",
    21: "not_on_allow_list",
    22: "no_authentication_method_available",
}


def error_name(code: int) -> str:
    return ERROR_NAMES.get(code, f"code_{code}")
