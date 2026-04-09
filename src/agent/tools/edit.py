"""Edit tool — string replacement in files.

Matches Claude Code's Edit tool: finds old_string in a file and replaces
with new_string. Fails if old_string is not found or not unique.
"""

from __future__ import annotations

import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class EditTool:
    """Edit files via exact string replacement."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="edit_file",
            description=(
                "Performs exact string replacements in files.\n\n"
                "Usage:\n"
                "- You must use your `Read` tool at least once in the conversation before editing. "
                "This tool will error if you attempt an edit without reading the file. \n"
                "- When editing text from Read tool output, ensure you preserve the exact indentation "
                "(tabs/spaces) as it appears AFTER the line number prefix. The line number prefix format is: "
                "line number + tab. Everything after that is the actual file content to match. "
                "Never include any part of the line number prefix in the old_string or new_string.\n"
                "- ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly required.\n"
                "- Only use emojis if the user explicitly requests it. Avoid adding emojis to files unless asked.\n"
                "- The edit will FAIL if `old_string` is not unique in the file. Either provide a larger string "
                "with more surrounding context to make it unique or use `replace_all` to change every instance of `old_string`.\n"
                "- Use `replace_all` for replacing and renaming strings across the file. "
                "This parameter is useful if you want to rename a variable for instance."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to edit.",
                    },
                    "old_string": {
                        "type": "string",
                        "description": "The exact string to find and replace.",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "The replacement string.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences (default false).",
                    },
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        """Check edit path for dangerous files and working directory."""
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
        old_string = input.get("old_string", "")
        new_string = input.get("new_string", "")

        if not file_path:
            return "file_path is required"
        if not old_string:
            return "old_string is required"
        if old_string == new_string:
            return "No changes to make: old_string and new_string are exactly the same."

        path = os.path.expanduser(file_path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)

        if not os.path.exists(path):
            return f"File does not exist: {file_path}"

        # Staleness check — must have been read first
        from agent.tools.file_state import check_staleness
        stale = check_staleness(path)
        if stale:
            return stale

        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        file_path = input.get("file_path", "")
        old_string = input.get("old_string", "")
        new_string = input.get("new_string", "")
        replace_all = input.get("replace_all", False)

        # Guard: validate_input catches this, but defend in depth
        if old_string == new_string:
            return ToolOutput(
                content="No changes to make: old_string and new_string are exactly the same.",
                is_error=True,
            )

        path = os.path.expanduser(file_path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)

        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except Exception as exc:
            return ToolOutput(content=f"Error reading file: {exc}", is_error=True)

        count = content.count(old_string)

        if count == 0:
            return ToolOutput(
                content=(
                    f"String to replace not found in file.\n"
                    f"String: {old_string[:200]}"
                ),
                is_error=True,
            )

        if count > 1 and not replace_all:
            return ToolOutput(
                content=(
                    f"Found {count} matches for old_string in {file_path}. "
                    f"To replace all occurrences, set replace_all to true. "
                    f"Otherwise, include more surrounding context to make old_string unique."
                ),
                is_error=True,
            )

        if replace_all:
            new_content = content.replace(old_string, new_string)
        else:
            new_content = content.replace(old_string, new_string, 1)

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new_content)
        except Exception as exc:
            return ToolOutput(content=f"Error writing file: {exc}", is_error=True)

        # Update tracked state
        from agent.tools.file_state import update_after_write
        update_after_write(path)

        if replace_all:
            return ToolOutput(
                content=f"The file {file_path} has been updated. All occurrences were successfully replaced."
            )

        return ToolOutput(
            content=f"The file {file_path} has been updated successfully."
        )
