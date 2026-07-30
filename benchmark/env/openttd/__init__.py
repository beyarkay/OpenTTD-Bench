"""Real-OpenTTD environment adapter (preview) and its admin-port plumbing."""

from __future__ import annotations

from .admin_client import AdminClient, AdminConnectionError
from .admin_protocol import PacketType, UpdateFrequency, UpdateType
from .adapter import OpenTTDEnvironment
from .process import OpenTTDLaunchError, OpenTTDServer, ServerConfig, discover_binary

__all__ = [
    "AdminClient",
    "AdminConnectionError",
    "OpenTTDEnvironment",
    "OpenTTDLaunchError",
    "OpenTTDServer",
    "PacketType",
    "ServerConfig",
    "UpdateFrequency",
    "UpdateType",
    "discover_binary",
]
