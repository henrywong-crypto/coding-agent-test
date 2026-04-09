"""Tool: update_hooks — lets the agent read and write its own Lua hook scripts.

This is the core of the self-improvement mechanism. The agent can:
  1. Read current hooks to understand its own behavior
  2. Write updated hooks to improve future query behavior
  3. The hooks are hot-reloaded immediately after writing

The agent uses this after observing conversation quality — e.g., noticing
that tool calls are failing, or that its approach isn't working, and then
modifying inject_messages, on_before_model, or other hooks to fix the pattern.

Safety:
  - Only writes to lua/hooks.lua (project-level) by default
  - Creates timestamped backups before overwriting
  - Validates Lua syntax before saving (lupa parse check)
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.tools import ToolOutput, ToolSpec

logger = logging.getLogger(__name__)

# Project-level hooks file
DEFAULT_HOOKS_PATH = Path("lua") / "hooks.lua"
BACKUP_DIR = Path("lua") / ".hook_backups"


class LuaEditTool:
    """Tool that lets the agent read/write its own Lua hooks."""

    def __init__(self, hooks_path: Path | None = None) -> None:
        self._hooks_path = hooks_path or DEFAULT_HOOKS_PATH
        self._hooks_ref: Any = None  # Set externally to the LuaHooks instance

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="update_hooks",
            description=(
                "Read or write the agent's Lua hook scripts to improve future behavior. "
                "Use action='read' to see current hooks. "
                "Use action='write' to update hooks with improved logic. "
                "Use action='patch' to replace a specific function. "
                "Hooks are hot-reloaded immediately after writing. "
                "Available hook functions: on_before_model, on_after_model, "
                "on_before_tools, on_after_tools, should_stop, on_error, "
                "inject_messages, on_compact, on_turn_complete."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "write", "patch"],
                        "description": (
                            "read: return current hooks file content. "
                            "write: replace entire hooks file. "
                            "patch: replace a single function by name."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": (
                            "For action='write': the full Lua hooks file content. "
                            "For action='patch': the new function definition."
                        ),
                    },
                    "function_name": {
                        "type": "string",
                        "description": "For action='patch': the function name to replace.",
                    },
                },
                "required": ["action"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False  # write/patch mutate the hooks file

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        action = input.get("action", "read")

        if action == "read":
            return self._read()
        elif action == "write":
            content = input.get("content")
            if not content:
                return ToolOutput(content="Error: 'content' required for write action", is_error=True)
            return self._write(content)
        elif action == "patch":
            fn_name = input.get("function_name")
            content = input.get("content")
            if not fn_name or not content:
                return ToolOutput(
                    content="Error: 'function_name' and 'content' required for patch action",
                    is_error=True,
                )
            return self._patch(fn_name, content)
        else:
            return ToolOutput(content=f"Error: unknown action '{action}'", is_error=True)

    def _read(self) -> ToolOutput:
        if not self._hooks_path.exists():
            return ToolOutput(content="No hooks file found. Create one with action='write'.")
        return ToolOutput(content=self._hooks_path.read_text())

    def _write(self, content: str) -> ToolOutput:
        # Validate Lua syntax
        err = self._validate_lua(content)
        if err:
            return ToolOutput(content=f"Lua syntax error: {err}", is_error=True)

        # Backup existing
        self._backup()

        # Write new content
        self._hooks_path.parent.mkdir(parents=True, exist_ok=True)
        self._hooks_path.write_text(content)

        # Hot-reload
        self._reload()

        return ToolOutput(content=f"Hooks updated and reloaded ({len(content)} chars)")

    def _patch(self, fn_name: str, new_fn: str) -> ToolOutput:
        """Replace a single function in the hooks file."""
        if not self._hooks_path.exists():
            return ToolOutput(content="No hooks file to patch. Use action='write' first.", is_error=True)

        current = self._hooks_path.read_text()

        # Find the function boundary: from "function <name>(" to the next "end" at the same indent level
        import re
        # Match function definition through to its closing 'end'
        # Pattern: function fn_name(args)\n...content...\nend
        pattern = rf"(function\s+{re.escape(fn_name)}\s*\([^)]*\).*?^end)"
        match = re.search(pattern, current, re.MULTILINE | re.DOTALL)

        if not match:
            return ToolOutput(
                content=f"Function '{fn_name}' not found in hooks file. Available functions can be seen with action='read'.",
                is_error=True,
            )

        # Build new content with the function replaced
        new_content = current[:match.start()] + new_fn.strip() + current[match.end():]

        # Validate
        err = self._validate_lua(new_content)
        if err:
            return ToolOutput(content=f"Lua syntax error in patched content: {err}", is_error=True)

        # Backup & write
        self._backup()
        self._hooks_path.write_text(new_content)
        self._reload()

        return ToolOutput(content=f"Function '{fn_name}' patched and reloaded")

    def _backup(self) -> None:
        """Create a timestamped backup of the current hooks file."""
        if not self._hooks_path.exists():
            return
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup = BACKUP_DIR / f"hooks_{ts}.lua"
        shutil.copy2(self._hooks_path, backup)
        logger.info("Backed up hooks to %s", backup)

    def _validate_lua(self, content: str) -> str | None:
        """Validate Lua syntax. Returns error message or None if valid."""
        try:
            from lupa import LuaRuntime  # type: ignore[import-untyped]
            lua = LuaRuntime()
            lua.execute(content)
            return None
        except ImportError:
            # Can't validate without lupa — allow it
            return None
        except Exception as exc:
            return str(exc)

    def _reload(self) -> None:
        """Hot-reload the hooks in the running LuaHooks instance."""
        if self._hooks_ref is not None:
            try:
                self._hooks_ref.reload(self._hooks_path)
                logger.info("Hot-reloaded hooks from %s", self._hooks_path)
            except Exception:
                logger.exception("Failed to hot-reload hooks")
