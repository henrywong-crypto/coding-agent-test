"""Immutable agent state threaded through the loop.

Each loop iteration creates a new AgentState via `next()`, documenting
*why* the loop continued via a Transition reason — matching Claude Code's
pattern from query.ts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Transition:
    """Documents why the loop continued to the next iteration."""

    reason: str
    # Possible reasons:
    #   "next_turn"                  — normal tool execution loop
    #   "max_output_tokens_escalate" — escalated to higher token limit
    #   "max_output_tokens_recovery" — multi-turn recovery with continuation msg
    #   "api_retry"                  — retrying after transient API error
    #   "compact_retry"              — retrying after context compaction (future)
    attempt: int = 0


# Escalated max output tokens (matches Claude Code's ESCALATED_MAX_TOKENS)
ESCALATED_MAX_TOKENS = 65_536

# Max recovery attempts for max_output_tokens (matches Claude Code's limit of 3)
MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3

# Max API retries for transient errors (429, 529)
MAX_API_RETRIES = 3


@dataclass
class AgentState:
    """All state for one agent run. Create new instances via next() at each
    loop continue site rather than mutating in place."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = ""
    model: str = "claude-sonnet-4-20250514"
    max_turns: int = 100
    turn: int = 0
    max_tokens: int = 16_384

    # --- Recovery tracking (reset on successful tool turn) ---
    max_output_retries: int = 0
    max_output_tokens_override: int | None = None
    has_attempted_compact: bool = False

    # --- API retry tracking (reset each turn) ---
    api_retry_count: int = 0

    # --- Token usage (cumulative, never reset) ---
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    # --- Abort flag ---
    interrupted: bool = False

    # --- Model fallback ---
    fallback_model: str | None = None

    # --- Extended thinking ---
    thinking_budget: int | None = None

    # --- Transition from previous iteration ---
    transition: Transition | None = None

    def next(self, **overrides: Any) -> AgentState:
        """Create a new state for the next loop iteration.

        Copies all fields, then applies overrides. Messages list is
        shallow-copied so the new state gets its own list reference.

        Usage:
            state = state.next(
                messages=[*state.messages, new_msg],
                turn=state.turn + 1,
                transition=Transition(reason="next_turn"),
            )
        """
        # Start with current field values
        vals: dict[str, Any] = {
            "messages": list(self.messages),  # shallow copy
            "system_prompt": self.system_prompt,
            "model": self.model,
            "max_turns": self.max_turns,
            "turn": self.turn,
            "max_tokens": self.max_tokens,
            "max_output_retries": self.max_output_retries,
            "max_output_tokens_override": self.max_output_tokens_override,
            "has_attempted_compact": self.has_attempted_compact,
            "api_retry_count": self.api_retry_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "interrupted": self.interrupted,
            "fallback_model": self.fallback_model,
            "thinking_budget": self.thinking_budget,
            "transition": self.transition,
        }
        vals.update(overrides)
        return AgentState(**vals)

    def next_turn_reset(self, **overrides: Any) -> AgentState:
        """Create state for a new tool turn — resets recovery guards.

        Like Claude Code query.ts lines 1720-1723: recovery counters
        reset after successful tool execution.
        """
        defaults = {
            "max_output_retries": 0,
            "max_output_tokens_override": None,
            "has_attempted_compact": False,
            "api_retry_count": 0,
            "transition": Transition(reason="next_turn"),
        }
        defaults.update(overrides)
        return self.next(**defaults)

    @property
    def effective_max_tokens(self) -> int:
        """The max_tokens to use for the current API call, considering overrides."""
        if self.max_output_tokens_override is not None:
            return self.max_output_tokens_override
        return self.max_tokens
