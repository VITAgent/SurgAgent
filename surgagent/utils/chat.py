"""
Conversation history management.

The :class:`Chat` object accumulates messages between the agent (``assistant``
role), the environment / tool responses (``tool`` role), and any system
prompts (``system`` role).  It is included in every observation so the agent
always has access to its full history.

The message format is intentionally compatible with the OpenAI Chat
Completions API so agent implementations can pass it directly to LLM clients.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Message:
    """A single turn in the conversation.

    Attributes
    ----------
    role : str
        ``"system"``, ``"user"``, ``"assistant"``, or ``"tool"``.
    content : str
        Message text.
    timestamp : float
        UTC Unix timestamp.
    metadata : dict
        Optional extra fields (tool name, step index, …).
    """

    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return an OpenAI-compatible message dict."""
        return {
            "role": self.role,
            "content": self.content,
        }

    def to_full_dict(self) -> dict[str, Any]:
        """Return the full message dict including timestamps and metadata."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "timestamp_local": datetime.fromtimestamp(
                self.timestamp, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "metadata": self.metadata,
        }


class Chat:
    """Ordered list of :class:`Message` objects for one episode.

    All messages are accessible as OpenAI-compatible dicts via the
    :attr:`messages` property.
    """

    def __init__(self) -> None:
        self._messages: list[Message] = []

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_message(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Append a new message.

        Parameters
        ----------
        role:
            Message role (``"system"``, ``"user"``, ``"assistant"``,
            ``"tool"``).
        content:
            Text content.
        metadata:
            Optional dict of extra fields stored alongside the message.
        """
        self._messages.append(
            Message(role=role, content=content, metadata=metadata or {})
        )

    def clear(self) -> None:
        """Remove all messages."""
        self._messages.clear()

    # ------------------------------------------------------------------
    # Read-only access
    # ------------------------------------------------------------------

    @property
    def messages(self) -> list[dict[str, str]]:
        """OpenAI-compatible list of ``{"role": ..., "content": ...}`` dicts."""
        return [m.to_dict() for m in self._messages]

    @property
    def full_messages(self) -> list[dict[str, Any]]:
        """Full message dicts including timestamps and metadata."""
        return [m.to_full_dict() for m in self._messages]

    def last(self, n: int = 1) -> list[dict[str, str]]:
        """Return the last *n* messages in OpenAI format."""
        return [m.to_dict() for m in self._messages[-n:]]

    def by_role(self, role: str) -> list[dict[str, str]]:
        """Filter messages by role."""
        return [m.to_dict() for m in self._messages if m.role == role]

    def __len__(self) -> int:
        return len(self._messages)

    def __str__(self) -> str:
        lines = []
        for msg in self._messages:
            ts = datetime.fromtimestamp(msg.timestamp, tz=timezone.utc).strftime(
                "%H:%M:%S"
            )
            lines.append(f"[{ts}] {msg.role.upper()}: {msg.content}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Chat(messages={len(self._messages)})"
