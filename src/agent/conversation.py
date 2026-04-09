"""ConversationEngine — persistent conversation state across prompts.

Like Claude Code's QueryEngine: holds a mutable messages array that grows
across submit() calls. The model sees full conversation history each turn.

Usage:
    engine = ConversationEngine(system_prompt="...", model="...", tools=registry)
    async for event in engine.submit("Fix the bug", client):
        print(event)
    # engine.messages now has full history
    async for event in engine.submit("Now add tests", client):
        # model sees both prompts + all previous responses
        print(event)
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic

from agent.events import Event
from agent.loop import agent_loop
from agent.lua_hooks import LuaHooks
from agent.state import AgentState
from agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path.home() / ".config" / "agent" / "sessions"


class ConversationEngine:
    """Persistent conversation state across prompts.

    The messages array grows across submit() calls — like Claude Code's
    QueryEngine.mutableMessages. Each submit() passes the full history
    to agent_loop, then captures the final state (with accumulated
    messages, tokens, turn count) when the loop completes.
    """

    def __init__(
        self,
        *,
        system_prompt: str = "",
        model: str = "claude-sonnet-4-20250514",
        tools: ToolRegistry | None = None,
        hooks: LuaHooks | None = None,
        max_turns: int = 100,
    ) -> None:
        self.system_prompt = system_prompt
        self.model = model
        self.tools = tools if tools is not None else ToolRegistry()
        self.hooks = hooks
        self.max_turns = max_turns

        # THE persistent state — like QueryEngine.mutableMessages
        self.messages: list[dict[str, Any]] = []
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.turn: int = 0

        self._created_at = datetime.now(timezone.utc).isoformat()
        self._interrupt_flag = threading.Event()

    def inject_memory(self, memory_store: Any) -> None:
        """Inject persistent memory into the system prompt.

        Appends memory guidance + frozen snapshots of MEMORY.md and USER.md.
        Called once at session start (frozen snapshot preserves prefix cache).
        """
        from agent.tools.memory import MEMORY_GUIDANCE

        parts = [self.system_prompt]
        parts.append("\n\n" + MEMORY_GUIDANCE)

        for target in ("user", "memory"):
            block = memory_store.format_for_system_prompt(target)
            if block:
                parts.append("\n\n" + block)

        self.system_prompt = "".join(parts)

    async def submit(
        self,
        prompt: str,
        client: anthropic.AsyncAnthropic,
        *,
        permission_context: Any | None = None,
    ) -> AsyncIterator[Event]:
        """Submit a prompt. Yields events. Messages accumulate automatically.

        After this async generator is fully consumed, self.messages contains
        the full conversation history including this prompt and response.
        """
        # Build AgentState from current persistent fields
        state = AgentState(
            system_prompt=self.system_prompt,
            model=self.model,
            max_turns=self.max_turns,
            messages=list(self.messages),  # Copy — loop creates new states
            total_input_tokens=self.total_input_tokens,
            total_output_tokens=self.total_output_tokens,
            turn=self.turn,
        )

        # Clear interrupt flag for new submission
        self._interrupt_flag.clear()

        # Mutable holder for the loop's final state
        state_out: list[AgentState] = []

        async for event in agent_loop(
            prompt,
            state=state,
            tools=self.tools,
            client=client,
            hooks=self.hooks,
            state_out=state_out,
            permission_context=permission_context,
            interrupt_flag=self._interrupt_flag,
        ):
            yield event

        # Capture accumulated state from the loop
        if state_out:
            final = state_out[-1]
            self.messages = final.messages
            self.total_input_tokens = final.total_input_tokens
            self.total_output_tokens = final.total_output_tokens
            self.turn = final.turn

    def interrupt(self) -> None:
        """Interrupt the current agent loop. Thread-safe."""
        self._interrupt_flag.set()

    def snapshot(self) -> AgentState:
        """Current state for event log snapshots."""
        return AgentState(
            system_prompt=self.system_prompt,
            model=self.model,
            max_turns=self.max_turns,
            messages=self.messages,
            total_input_tokens=self.total_input_tokens,
            total_output_tokens=self.total_output_tokens,
            turn=self.turn,
        )

    def reset(self) -> None:
        """Clear conversation. Like starting a new QueryEngine."""
        self.messages.clear()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.turn = 0

    # ------------------------------------------------------------------
    # Session persistence
    # ------------------------------------------------------------------

    def save(self, name: str, directory: Path | None = None) -> Path:
        """Save conversation to JSON file.

        Returns the path of the saved file.
        """
        dir_ = directory or SESSIONS_DIR
        dir_.mkdir(parents=True, exist_ok=True)
        path = dir_ / f"{name}.json"

        data = {
            "version": 1,
            "model": self.model,
            "system_prompt": self.system_prompt,
            "messages": self.messages,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "turn": self.turn,
            "max_turns": self.max_turns,
            "created_at": self._created_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(data, indent=2, default=str))
        logger.info("Session saved to %s", path)
        return path

    @classmethod
    def load(
        cls,
        name: str,
        directory: Path | None = None,
        *,
        tools: ToolRegistry | None = None,
        hooks: LuaHooks | None = None,
    ) -> ConversationEngine:
        """Load conversation from JSON file."""
        dir_ = directory or SESSIONS_DIR
        path = dir_ / f"{name}.json"

        data = json.loads(path.read_text())

        engine = cls(
            system_prompt=data.get("system_prompt", ""),
            model=data.get("model", "claude-sonnet-4-20250514"),
            tools=tools,
            hooks=hooks,
            max_turns=data.get("max_turns", 100),
        )
        engine.messages = data.get("messages", [])
        engine.total_input_tokens = data.get("total_input_tokens", 0)
        engine.total_output_tokens = data.get("total_output_tokens", 0)
        engine.turn = data.get("turn", 0)
        engine._created_at = data.get("created_at", engine._created_at)

        logger.info("Session loaded from %s (%d messages)", path, len(engine.messages))
        return engine

    @staticmethod
    def list_sessions(directory: Path | None = None) -> list[str]:
        """List saved session names."""
        dir_ = directory or SESSIONS_DIR
        if not dir_.exists():
            return []
        return sorted(p.stem for p in dir_.glob("*.json"))
