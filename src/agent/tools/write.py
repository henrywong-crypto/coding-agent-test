"""Write tool — create or overwrite files.

Matches Claude Code's Write tool: writes content to a file,
creates parent directories as needed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class WriteTool:
    """Write content to a file (create or overwrite)."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="write_file",
            description=(
                "Writes a file to the local filesystem.\n\n"
                "Usage:\n"
                "- This tool will overwrite the existing file if there is one at the provided path.\n"
                "- If this is an existing file, you MUST use the Read tool first to read the file's contents. "
                "This tool will fail if you did not read the file first.\n"
                "- Prefer the Edit tool for modifying existing files — it only sends the diff. "
                "Only use this tool to create new files or for complete rewrites.\n"
                "- NEVER create documentation files (*.md) or README files unless explicitly requested by the User.\n"
                "- Only use emojis if the user explicitly requests it. Avoid writing emojis to files unless asked."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "The full content to write to the file.",
                    },
                },
                "required": ["file_path", "content"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        """Check write path for dangerous files and working directory."""
        from agent.permissions import PermissionBehavior, PermissionResult
        from agent.permissions_path import check_write_path
        file_path = input.get("file_path", "")
        if not file_path:
            return None
        allowed, reason = check_write_path(file_path, getattr(context, "working_directory", None))
        if allowed:
            return PermissionResult(behavior=PermissionBehavior.ALLOW, reason=reason)
        if "Dangerous file" in reason or "Blocked device" in reason:
            return PermissionResult(behavior=PermissionBehavior.ASK, reason=reason, safety_check=True)
        return PermissionResult(behavior=PermissionBehavior.ASK, reason=reason)

    def get_permission_content(self, input: dict[str, Any]) -> str:
        return input.get("file_path", "")

    def validate_input(self, input: dict[str, Any]) -> str | None:
        file_path = input.get("file_path", "")
        if not file_path:
            return "file_path is required"
        if "content" not in input:
            return "content is required"

        path = os.path.expanduser(file_path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)

        # Staleness check for existing files
        if os.path.exists(path):
            from agent.tools.file_state import check_staleness
            stale = check_staleness(path)
            if stale:
                return stale
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        file_path = input.get("file_path", "")
        content = input.get("content", "")

        path = os.path.expanduser(file_path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)

        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            existed = os.path.exists(path)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)

            # Update tracked state after write
            from agent.tools.file_state import update_after_write
            update_after_write(path)

            action = "Updated" if existed else "Created"
            if existed:
                return ToolOutput(content=f"The file {file_path} has been updated successfully.")
            else:
                return ToolOutput(content=f"File created successfully at: {file_path}")

        except PermissionError:
            return ToolOutput(content=f"Error: permission denied writing {file_path}", is_error=True)
        except Exception as exc:
            return ToolOutput(content=f"Error writing file: {exc}", is_error=True)
