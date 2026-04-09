"""Glob tool — find files by pattern.

Matches Claude Code's Glob tool: fast file pattern matching using
Python's pathlib.glob / glob module.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agent.tools import ToolOutput, ToolSpec

MAX_RESULTS = 500


class GlobTool:
    """Find files by glob pattern."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="glob",
            description=(
                "- Fast file pattern matching tool that works with any codebase size\n"
                "- Supports glob patterns like \"**/*.js\" or \"src/**/*.ts\"\n"
                "- Returns matching file paths sorted by modification time\n"
                "- Use this tool when you need to find files by name patterns\n"
                "- When you are doing an open ended search that may require multiple rounds of globbing and grepping, "
                "use the Agent tool instead"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern (e.g., '**/*.py', 'src/**/*.ts').",
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search in. Defaults to cwd.",
                    },
                },
                "required": ["pattern"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        from agent.permissions import PermissionBehavior, PermissionResult
        from agent.permissions_path import check_read_path
        search_dir = input.get("path", "")
        if not search_dir:
            return PermissionResult(behavior=PermissionBehavior.ALLOW, reason="Using cwd")
        allowed, reason = check_read_path(search_dir, getattr(context, "working_directory", None))
        if allowed:
            return PermissionResult(behavior=PermissionBehavior.ALLOW, reason=reason)
        return PermissionResult(behavior=PermissionBehavior.ASK, reason=reason)

    def get_permission_content(self, input: dict[str, Any]) -> str:
        return input.get("path", "")

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("pattern", ""):
            return "pattern is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        pattern = input.get("pattern", "")
        if not pattern:
            return ToolOutput(content="Error: pattern is required", is_error=True)

        search_dir = input.get("path", "")
        if search_dir:
            search_dir = os.path.expanduser(search_dir)
            if not os.path.isabs(search_dir):
                search_dir = os.path.join(os.getcwd(), search_dir)
        else:
            search_dir = os.getcwd()

        if not os.path.isdir(search_dir):
            return ToolOutput(content=f"Error: directory not found: {search_dir}", is_error=True)

        try:
            base = Path(search_dir)
            matches = list(base.glob(pattern))

            # Filter out directories, only return files
            files = [m for m in matches if m.is_file()]

            # Sort by modification time (newest first)
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

            if not files:
                return ToolOutput(content=f"No files found matching '{pattern}' in {search_dir}")

            truncated = len(files) > MAX_RESULTS
            files = files[:MAX_RESULTS]

            # Return relative paths
            lines = []
            for f in files:
                try:
                    rel = f.relative_to(base)
                except ValueError:
                    rel = f
                lines.append(str(rel))

            result = "\n".join(lines)
            if truncated:
                result += f"\n\n... (truncated, showing first {MAX_RESULTS} of {len(matches)} matches)"

            return ToolOutput(content=result)

        except Exception as exc:
            return ToolOutput(content=f"Error: {exc}", is_error=True)
