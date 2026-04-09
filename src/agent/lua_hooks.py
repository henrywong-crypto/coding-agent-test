"""Lua hook bridge using lupa.

Two-layer hook system:
  1. Global hooks: ~/.config/agent/hooks.lua — learned preferences across all projects
  2. Project hooks: ./lua/hooks.lua — project-specific overrides

Hooks are called at fixed points in the agent loop. They receive rich context
(model output, tool I/O, full text) — not just counters — so Lua can make
informed decisions and learn from outcomes.

Inspired by:
  - Claude Code: PreToolUse/PostToolUse with full tool I/O, updatedInput
  - Hermes Agent: Memory provider pattern, system prompt composition
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from agent.state import AgentState

logger = logging.getLogger(__name__)

# Default paths
GLOBAL_HOOKS_DIR = Path.home() / ".config" / "agent"
GLOBAL_HOOKS_PATH = GLOBAL_HOOKS_DIR / "hooks.lua"
PROJECT_HOOKS_PATH = Path("lua") / "hooks.lua"


def _safe_json(obj: Any, max_chars: int = 4000) -> str:
    """Convert to JSON string, truncating if too large."""
    try:
        s = json.dumps(obj, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        s = str(obj)
    if len(s) > max_chars:
        return s[:max_chars] + "... [truncated]"
    return s


class LuaHooks:
    """Bridge between the Python agent loop and Lua hook scripts.

    Loads hooks in order: global first, then project. Project functions
    override global ones (last definition wins in Lua).
    """

    def __init__(
        self,
        *,
        global_path: str | Path | None = None,
        project_path: str | Path | None = None,
    ) -> None:
        try:
            from lupa import LuaRuntime  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("lupa not installed — Lua hooks disabled")
            self._lua = None
            self._loaded_paths: list[Path] = []
            return

        self._lua = LuaRuntime(unpack_returned_tuples=True)
        self._loaded_paths: list[Path] = []

        # Resolve paths
        gp = Path(global_path) if global_path else GLOBAL_HOOKS_PATH
        pp = Path(project_path) if project_path else PROJECT_HOOKS_PATH

        # Load global first (base layer)
        self._load_script(gp, label="global")
        # Load project second (overrides)
        self._load_script(pp, label="project")

    def _load_script(self, path: Path, label: str = "") -> bool:
        if self._lua is None:
            return False
        if not path.exists():
            return False
        try:
            self._lua.execute(path.read_text())
            self._loaded_paths.append(path)
            logger.info("Loaded %s hooks from %s", label, path)
            return True
        except Exception:
            logger.exception("Failed to load %s hooks from %s", label, path)
            return False

    @property
    def available(self) -> bool:
        return self._lua is not None

    @property
    def loaded_paths(self) -> list[Path]:
        return list(self._loaded_paths)

    def _call(self, fn_name: str, *args: Any) -> Any:
        """Call a Lua function by name, returning None if it doesn't exist."""
        if self._lua is None:
            return None
        g = self._lua.globals()
        fn = g[fn_name] if fn_name in g else None
        if fn is None:
            return None
        try:
            return fn(*args)
        except Exception:
            logger.exception("Lua hook '%s' raised an error", fn_name)
            return None

    def _to_lua_table(self, d: dict) -> Any:
        """Convert a Python dict to a Lua table."""
        if self._lua is None:
            return d
        return self._lua.table_from(d)

    # -----------------------------------------------------------------------
    # State serialization — rich context, not just counters
    # -----------------------------------------------------------------------

    def _state_to_lua(self, state: AgentState) -> Any:
        """Convert AgentState to a Lua table with full metadata.

        Includes message history as JSON so Lua can make informed decisions
        about the conversation (detect patterns, build reflections, etc).
        """
        d = {
            "turn": state.turn,
            "max_turns": state.max_turns,
            "model": state.model,
            "max_tokens": state.max_tokens,
            "effective_max_tokens": state.effective_max_tokens,
            "total_input_tokens": state.total_input_tokens,
            "total_output_tokens": state.total_output_tokens,
            "interrupted": state.interrupted,
            "message_count": len(state.messages),
            "max_output_retries": state.max_output_retries,
            "api_retry_count": state.api_retry_count,
            "transition_reason": state.transition.reason if state.transition else "",
            "system_prompt": state.system_prompt,
            # Full message history as JSON (for pattern detection, reflection, etc.)
            "messages_json": _safe_json(state.messages, max_chars=50_000),
            # Last N messages for quick access without parsing full history
            "last_messages_json": _safe_json(state.messages[-10:], max_chars=20_000),
        }
        if self._lua is None:
            return d
        return self._lua.table_from(d)

    def _apply_lua_overrides(self, state: AgentState, lua_result: Any) -> dict[str, Any]:
        """Extract field overrides from Lua table result."""
        if lua_result is None or self._lua is None:
            return {}
        try:
            if hasattr(lua_result, "items"):
                d = dict(lua_result)
            elif isinstance(lua_result, dict):
                d = lua_result
            else:
                return {}
        except Exception:
            return {}

        overrides: dict[str, Any] = {}
        if "max_turns" in d:
            overrides["max_turns"] = int(d["max_turns"])
        if "max_tokens" in d:
            overrides["max_tokens"] = int(d["max_tokens"])
        if "model" in d:
            overrides["model"] = str(d["model"])
        if "interrupted" in d:
            overrides["interrupted"] = bool(d["interrupted"])
        if "system_prompt" in d:
            overrides["system_prompt"] = str(d["system_prompt"])
        return overrides

    # -----------------------------------------------------------------------
    # Hook points — each gets the data it needs to make decisions
    # -----------------------------------------------------------------------

    def on_before_model(self, state: AgentState) -> AgentState:
        """Called before each model API call.

        Lua receives: full state table (including system_prompt).
        Lua can modify: model, max_tokens, max_turns, system_prompt, interrupted.
        """
        lua_state = self._state_to_lua(state)
        result = self._call("on_before_model", lua_state)
        overrides = self._apply_lua_overrides(state, result)
        if overrides:
            return state.next(**overrides)
        return state

    def on_after_model(
        self, state: AgentState, assistant_msg: dict[str, Any]
    ) -> AgentState:
        """Called after model responds.

        Lua receives: state + model_output table with:
          - text: the model's text response
          - tool_calls: list of {name, input} tables
          - stop_reason: why the model stopped
        Lua can modify: model, max_tokens, max_turns, system_prompt, interrupted.
        """
        lua_state = self._state_to_lua(state)

        # Build rich output context for Lua
        text_parts = []
        tool_calls = []
        for block in assistant_msg.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append({
                    "name": block.get("name", ""),
                    "input": _safe_json(block.get("input", {})),
                })

        output_table = self._to_lua_table({
            "text": "\n".join(text_parts),
            "tool_call_count": len(tool_calls),
            "tool_calls_json": _safe_json(tool_calls),
        })

        result = self._call("on_after_model", lua_state, output_table)
        overrides = self._apply_lua_overrides(state, result)
        if overrides:
            return state.next(**overrides)
        return state

    def on_before_tools(
        self, state: AgentState, tool_calls: list[Any]
    ) -> list[Any]:
        """Called before tool execution.

        Lua receives: state + tools table with per-tool {name, input_json}.
        Lua returns: filtered/reordered list of tool indices to keep,
                     or nil to keep all.
        """
        lua_state = self._state_to_lua(state)

        # Build per-tool detail table
        tools_info = []
        for tc in tool_calls:
            tools_info.append({
                "name": tc.name if hasattr(tc, "name") else str(tc),
                "input_json": _safe_json(
                    tc.input if hasattr(tc, "input") else {}, max_chars=2000
                ),
            })

        if self._lua is None:
            return tool_calls

        lua_tools = self._to_lua_table({
            "count": len(tools_info),
            "tools_json": _safe_json(tools_info),
        })

        result = self._call("on_before_tools", lua_state, lua_tools)

        # If Lua returns a table of indices, filter tool_calls
        if result is not None and hasattr(result, "__iter__"):
            try:
                indices = [int(v) for v in result.values()]
                filtered = [tool_calls[i - 1] for i in indices if 1 <= i <= len(tool_calls)]
                if filtered:
                    return filtered
            except (ValueError, IndexError, AttributeError):
                pass

        return tool_calls

    def on_after_tools(
        self, state: AgentState, results: list[Any]
    ) -> AgentState:
        """Called after all tool results collected.

        Lua receives: state + results table with per-tool:
          - name, output (truncated), is_error, was_truncated
        Lua can modify: model, max_tokens, max_turns, system_prompt, interrupted.
        """
        lua_state = self._state_to_lua(state)

        results_info = []
        for r in results:
            results_info.append({
                "name": getattr(r, "name", ""),
                "output": str(getattr(r, "output", ""))[:2000],
                "is_error": bool(getattr(r, "is_error", False)),
                "was_truncated": bool(getattr(r, "was_truncated", False)),
            })

        results_table = self._to_lua_table({
            "count": len(results_info),
            "results_json": _safe_json(results_info),
        })

        result = self._call("on_after_tools", lua_state, results_table)
        overrides = self._apply_lua_overrides(state, result)
        if overrides:
            return state.next(**overrides)
        return state

    def should_stop(self, state: AgentState) -> bool:
        """Override stop decision.

        Lua receives: full state table.
        Return true to force stop even when tools are pending.
        """
        lua_state = self._state_to_lua(state)
        result = self._call("should_stop", lua_state)
        if result is None:
            return False
        return bool(result)

    def on_error(self, state: AgentState, error: Exception) -> str:
        """Handle errors.

        Lua receives: state + error_msg string.
        Return 'retry', 'skip', or 'abort'.
        """
        lua_state = self._state_to_lua(state)
        result = self._call("on_error", lua_state, str(error))
        if result in ("retry", "skip", "abort"):
            return result
        return "abort"

    def inject_messages(self, state: AgentState) -> list[dict[str, Any]] | None:
        """Called before model — Lua can inject extra messages into the conversation.

        Lua receives: state table.
        Return: a JSON string of messages to inject, or nil for none.

        This enables:
          - Reflection ("Think about whether your approach is working")
          - Planning ("Before coding, outline your steps")
          - Memory recall ("Remember: this project uses pytest, not unittest")
        """
        lua_state = self._state_to_lua(state)
        result = self._call("inject_messages", lua_state)
        if result is None:
            return None

        # Lua returns a JSON string of messages
        try:
            if isinstance(result, str):
                msgs = json.loads(result)
            elif hasattr(result, "values"):
                # Lua table — try to convert
                msgs = [dict(v) if hasattr(v, "items") else v for v in result.values()]
            else:
                return None

            if isinstance(msgs, list):
                return msgs
            if isinstance(msgs, dict):
                return [msgs]
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        return None

    def on_compact(self, state: AgentState) -> list[dict[str, Any]] | None:
        """Called before context compaction.

        Lua receives: state table (with messages_json for full history).
        Return: a JSON string of compacted messages, or nil for default compaction.

        This lets Lua implement custom compaction strategies — e.g., keeping
        messages that mention specific files, or adding custom summary context.
        """
        lua_state = self._state_to_lua(state)
        result = self._call("on_compact", lua_state)
        if result is None:
            return None

        try:
            if isinstance(result, str):
                msgs = json.loads(result)
            elif hasattr(result, "values"):
                msgs = [dict(v) if hasattr(v, "items") else v for v in result.values()]
            else:
                return None

            if isinstance(msgs, list):
                return msgs
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        return None

    # -----------------------------------------------------------------------
    # Self-improvement hooks
    # -----------------------------------------------------------------------

    def on_turn_complete(
        self, state: AgentState, turn_info: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Called after each complete turn (model call + tool execution).

        Lua receives: state + turn_info table with:
          - turn: current turn number
          - had_tool_calls: boolean
          - tool_error_count: number of failed tools
          - tool_names: comma-separated list of tools used
          - text_length: length of model's text response
          - stop_reason: why the model stopped
          - elapsed_ms: wall-clock time for the turn (if available)

        Return: table with optional fields:
          - improve: boolean — if true, the agent should consider self-improvement
          - reason: string — why improvement is suggested
          - suggestion: string — what to change in the hooks

        This is the feedback signal for self-improvement. Lua can detect
        patterns (repeated errors, inefficient tool use, etc.) and recommend
        that the agent update its own hooks.
        """
        lua_state = self._state_to_lua(state)
        lua_info = self._to_lua_table(turn_info)
        result = self._call("on_turn_complete", lua_state, lua_info)

        if result is None:
            return None
        if hasattr(result, "items"):
            d = dict(result)
            return {str(k): v for k, v in d.items()}
        return None

    # -----------------------------------------------------------------------
    # UI hooks
    # -----------------------------------------------------------------------

    def on_ui_status(self, state: AgentState) -> str:
        """Called before status bar refresh.

        Lua receives: state table.
        Return: custom_status string, or nil for no custom status.
        """
        lua_state = self._state_to_lua(state)
        result = self._call("on_ui_status", lua_state)
        if result is None:
            return ""
        # Lua may return a table with custom_status, or a string
        if isinstance(result, str):
            return result
        if hasattr(result, "items"):
            d = dict(result)
            return str(d.get("custom_status", ""))
        return ""

    def on_ui_render(self, state: AgentState, event_info: dict[str, Any]) -> dict[str, str] | None:
        """Called before rendering an event.

        Lua receives: state + event_info table with type, name, etc.
        Return: table with style/prefix overrides, or nil for defaults.
        """
        lua_state = self._state_to_lua(state)
        lua_event = self._to_lua_table(event_info)
        result = self._call("on_ui_render", lua_state, lua_event)
        if result is None:
            return None
        if hasattr(result, "items"):
            return {str(k): str(v) for k, v in dict(result).items()}
        return None

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def reload(self, script_path: str | Path) -> None:
        """Hot-reload a single Lua script."""
        if self._lua is None:
            return
        path = Path(script_path)
        if path.exists():
            self._lua.execute(path.read_text())
            logger.info("Reloaded Lua hooks from %s", path)

    def reload_all(self) -> None:
        """Re-execute all loaded scripts in original order."""
        if self._lua is None:
            return
        for path in self._loaded_paths:
            if path.exists():
                self._lua.execute(path.read_text())
        logger.info("Reloaded all hooks: %s", self._loaded_paths)
