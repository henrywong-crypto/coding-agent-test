"""Read tool — read file contents.

Matches Claude Code's Read tool: reads files with optional line range,
handles binary detection, returns content with line numbers.
"""

from __future__ import annotations

import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class ReadTool:
    """Read file contents from disk."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="read_file",
            description=(
                "Reads a file from the local filesystem. You can access any file directly by using this tool.\n"
                "Assume this tool is able to read all files on the machine. If the User provides a path to a file assume that path is valid. "
                "It is okay to read a file that does not exist; an error will be returned.\n\n"
                "Usage:\n"
                "- The file_path parameter must be an absolute path, not a relative path\n"
                "- By default, it reads up to 2000 lines starting from the beginning of the file\n"
                "- You can optionally specify a line offset and limit (especially handy for long files), "
                "but it's recommended to read the whole file by not providing these parameters\n"
                "- Results are returned using cat -n format, with line numbers starting at 1\n"
                "- This tool allows Claude Code to read images (eg PNG, JPG, etc). When reading an image file "
                "the contents are presented visually as Claude Code is a multimodal LLM.\n"
                "- This tool can read PDF files (.pdf). For large PDFs (more than 10 pages), you MUST provide "
                "the pages parameter to read specific page ranges (e.g., pages: \"1-5\"). Maximum 20 pages per request.\n"
                "- This tool can read Jupyter notebooks (.ipynb files) and returns all cells with their outputs, "
                "combining code, text, and visualizations.\n"
                "- This tool can only read files, not directories. To read a directory, use an ls command via the Bash tool.\n"
                "- You will regularly be asked to read screenshots. If the user provides a path to a screenshot, "
                "ALWAYS use this tool to view the file at the path. This tool will work with all temporary file paths.\n"
                "- If you read a file that exists but has empty contents you will receive a system reminder warning "
                "in place of file contents."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to read (absolute or relative to cwd).",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Start reading from this line number (0-based). Default: 0.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read. Default: 2000.",
                    },
                    "pages": {
                        "type": "string",
                        "description": 'Page range for PDF files (e.g., "1-5", "3", "10-20"). Only applicable to PDF files. Maximum 20 pages per request.',
                    },
                },
                "required": ["file_path"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        """Check read path for blocked devices and dangerous files."""
        from agent.permissions import PermissionBehavior, PermissionResult
        from agent.permissions_path import check_read_path
        file_path = input.get("file_path", "")
        if not file_path:
            return None
        allowed, reason = check_read_path(file_path, getattr(context, "working_directory", None))
        if allowed:
            return PermissionResult(behavior=PermissionBehavior.ALLOW, reason=reason)
        if "Blocked device" in reason:
            return PermissionResult(behavior=PermissionBehavior.DENY, reason=reason, safety_check=True)
        return PermissionResult(behavior=PermissionBehavior.ASK, reason=reason)

    def get_permission_content(self, input: dict[str, Any]) -> str:
        return input.get("file_path", "")

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("file_path", ""):
            return "file_path is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        file_path = input.get("file_path", "")
        if not file_path:
            return ToolOutput(content="Error: file_path is required", is_error=True)

        path = os.path.expanduser(file_path)
        if not os.path.isabs(path):
            path = os.path.join(os.getcwd(), path)

        if not os.path.exists(path):
            return ToolOutput(content=f"Error: file not found: {file_path}", is_error=True)

        if os.path.isdir(path):
            return ToolOutput(
                content=f"Error: '{file_path}' is a directory, not a file. Use bash with 'ls' to list directory contents.",
                is_error=True,
            )

        offset = max(input.get("offset", 0), 0)
        limit = input.get("limit", 2000)
        if limit <= 0:
            limit = 2000

        try:
            # Check for binary files
            with open(path, "rb") as f:
                chunk = f.read(8192)
                if b"\x00" in chunk:
                    return ToolOutput(content=f"Binary file: {file_path} ({os.path.getsize(path)} bytes)")

            with open(path, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

            total_lines = len(lines)
            selected = lines[offset : offset + limit]

            # Format with line numbers (1-based like cat -n)
            numbered: list[str] = []
            for i, line in enumerate(selected, start=offset + 1):
                numbered.append(f"{i}\t{line.rstrip()}")

            result = "\n".join(numbered)

            if offset + limit < total_lines:
                result += f"\n\n... ({total_lines - offset - limit} more lines, use offset={offset + limit} to continue)"

            if not result:
                result = "(empty file)"

            # Track read state for staleness detection
            from agent.tools.file_state import record_read
            record_read(path)

            return ToolOutput(content=result)

        except PermissionError:
            return ToolOutput(content=f"Error: permission denied reading {file_path}", is_error=True)
        except Exception as exc:
            return ToolOutput(content=f"Error reading file: {exc}", is_error=True)
