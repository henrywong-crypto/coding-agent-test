"""Grep tool — search file contents by regex.

Matches Claude Code's Grep tool: regex search across files with
context lines and multiple output modes.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any

from agent.tools import ToolOutput, ToolSpec

MAX_RESULTS = 250


class GrepTool:
    """Search file contents by regex pattern."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="grep",
            description=(
                "A powerful search tool built on ripgrep\n\n"
                "  Usage:\n"
                "  - ALWAYS use Grep for search tasks. NEVER invoke `grep` or `rg` as a Bash command. "
                "The Grep tool has been optimized for correct permissions and access.\n"
                "  - Supports full regex syntax (e.g., \"log.*Error\", \"function\\\\s+\\\\w+\")\n"
                "  - Filter files with glob parameter (e.g., \"*.js\", \"**/*.tsx\") or type parameter "
                "(e.g., \"js\", \"py\", \"rust\")\n"
                "  - Output modes: \"content\" shows matching lines, \"files_with_matches\" shows only file paths "
                "(default), \"count\" shows match counts\n"
                "  - Use Agent tool for open-ended searches requiring multiple rounds\n"
                "  - Pattern syntax: Uses ripgrep (not grep) - literal braces need escaping "
                "(use `interface\\\\{\\\\}` to find `interface{}` in Go code)\n"
                "  - Multiline matching: By default patterns match within single lines only. "
                "For cross-line patterns like `struct \\\\{[\\\\s\\\\S]*?field`, use `multiline: true`"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "The regular expression pattern to search for in file contents",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search in (rg PATH). Defaults to current working directory.",
                    },
                    "glob": {
                        "type": "string",
                        "description": 'Glob pattern to filter files (e.g. "*.js", "*.{ts,tsx}") - maps to rg --glob',
                    },
                    "type": {
                        "type": "string",
                        "description": "File type to search (rg --type). Common types: js, py, rust, go, java, etc.",
                    },
                    "output_mode": {
                        "type": "string",
                        "enum": ["content", "files_with_matches", "count"],
                        "description": 'Output mode: "content" shows matching lines, "files_with_matches" shows file paths (default), "count" shows match counts.',
                    },
                    "-B": {
                        "type": "number",
                        "description": "Number of lines to show before each match (rg -B). Requires output_mode: content.",
                    },
                    "-A": {
                        "type": "number",
                        "description": "Number of lines to show after each match (rg -A). Requires output_mode: content.",
                    },
                    "-C": {
                        "type": "number",
                        "description": "Alias for context.",
                    },
                    "context": {
                        "type": "number",
                        "description": "Number of lines to show before and after each match (rg -C). Requires output_mode: content.",
                    },
                    "-n": {
                        "type": "boolean",
                        "description": "Show line numbers in output (rg -n). Requires output_mode: content. Defaults to true.",
                    },
                    "-i": {
                        "type": "boolean",
                        "description": "Case insensitive search (rg -i)",
                    },
                    "head_limit": {
                        "type": "number",
                        "description": "Limit output to first N lines/entries. Defaults to 250 when unspecified. Pass 0 for unlimited.",
                    },
                    "offset": {
                        "type": "number",
                        "description": "Skip first N lines/entries before applying head_limit. Defaults to 0.",
                    },
                    "multiline": {
                        "type": "boolean",
                        "description": "Enable multiline mode where . matches newlines and patterns can span lines (rg -U --multiline-dotall). Default: false.",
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
        search_path = input.get("path", "")
        if not search_path:
            return PermissionResult(behavior=PermissionBehavior.ALLOW, reason="Using cwd")
        allowed, reason = check_read_path(search_path, getattr(context, "working_directory", None))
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

        search_path = input.get("path", "")
        if search_path:
            search_path = os.path.expanduser(search_path)
            if not os.path.isabs(search_path):
                search_path = os.path.join(os.getcwd(), search_path)
        else:
            search_path = os.getcwd()

        if not os.path.exists(search_path):
            return ToolOutput(content=f"Error: path not found: {search_path}", is_error=True)

        # Try ripgrep first, fall back to Python
        rg = _find_rg()
        if rg:
            return self._rg_search(rg, pattern, search_path, input)
        return self._python_search(pattern, search_path, input)

    def _rg_search(
        self, rg: str, pattern: str, search_path: str, input: dict[str, Any]
    ) -> ToolOutput:
        """Search using ripgrep (fast)."""
        output_mode = input.get("output_mode", "files_with_matches")
        head_limit = input.get("head_limit", MAX_RESULTS)
        if head_limit == 0:
            head_limit = 100000  # effectively unlimited
        offset = input.get("offset", 0)

        cmd = [rg, "--no-heading", "--color=never"]

        if output_mode == "files_with_matches":
            cmd.append("-l")
        elif output_mode == "count":
            cmd.append("-c")
        else:
            # content mode
            show_line_nums = input.get("-n", True)
            if show_line_nums:
                cmd.append("--line-number")

        if input.get("-i") or input.get("case_insensitive"):
            cmd.append("-i")

        if input.get("multiline"):
            cmd.extend(["-U", "--multiline-dotall"])

        # Context lines (only for content mode)
        if output_mode == "content":
            ctx = input.get("context") or input.get("-C")
            if ctx and ctx > 0:
                cmd.extend(["-C", str(int(ctx))])
            else:
                before = input.get("-B")
                after = input.get("-A")
                if before and before > 0:
                    cmd.extend(["-B", str(int(before))])
                if after and after > 0:
                    cmd.extend(["-A", str(int(after))])

        # Legacy context param
        elif input.get("context") and not input.get("output_mode"):
            ctx = input.get("context")
            if ctx and ctx > 0:
                cmd.extend(["-C", str(ctx)])

        glob_pattern = input.get("glob")
        if glob_pattern:
            cmd.extend(["--glob", glob_pattern])

        type_filter = input.get("type")
        if type_filter:
            cmd.extend(["--type", type_filter])

        cmd.extend(["--max-count", "1000"])
        cmd.append(pattern)
        cmd.append(search_path)

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            output = result.stdout
            if not output and result.returncode == 1:
                return ToolOutput(content=f"No matches found for '{pattern}'")
            if result.returncode > 1:
                return ToolOutput(
                    content=f"Error: {result.stderr or 'ripgrep failed'}",
                    is_error=True,
                )

            lines = output.strip().split("\n")

            # Apply offset
            if offset > 0:
                lines = lines[offset:]

            # Apply head_limit
            truncated = False
            if len(lines) > head_limit:
                lines = lines[:head_limit]
                truncated = True

            output = "\n".join(lines)
            if truncated:
                output += f"\n\n... (truncated to {head_limit} results)"

            return ToolOutput(content=output)

        except subprocess.TimeoutExpired:
            return ToolOutput(content="Search timed out after 30s", is_error=True)
        except Exception as exc:
            return ToolOutput(content=f"Error: {exc}", is_error=True)

    def _python_search(
        self, pattern: str, search_path: str, input: dict[str, Any]
    ) -> ToolOutput:
        """Fallback: search using Python re module."""
        flags = re.IGNORECASE if (input.get("-i") or input.get("case_insensitive")) else 0
        if input.get("multiline"):
            flags |= re.DOTALL

        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            return ToolOutput(content=f"Invalid regex: {exc}", is_error=True)

        output_mode = input.get("output_mode", "files_with_matches")
        files_only = output_mode == "files_with_matches"
        count_mode = output_mode == "count"
        context = input.get("context") or input.get("-C") or 0
        head_limit = input.get("head_limit", MAX_RESULTS)
        if head_limit == 0:
            head_limit = 100000
        offset = input.get("offset", 0)
        glob_filter = input.get("glob")
        results: list[str] = []

        if os.path.isfile(search_path):
            files_to_search = [search_path]
        else:
            from pathlib import Path
            base = Path(search_path)
            if glob_filter:
                files_to_search = [str(f) for f in base.rglob(glob_filter) if f.is_file()]
            else:
                files_to_search = [str(f) for f in base.rglob("*") if f.is_file()]

        for filepath in files_to_search[:1000]:  # Cap files searched
            try:
                with open(filepath, encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
            except (PermissionError, OSError):
                continue

            match_count = 0
            for i, line in enumerate(lines):
                if regex.search(line):
                    match_count += 1
                    if files_only:
                        results.append(filepath)
                        break

                    if count_mode:
                        continue

                    # Add context
                    start = max(0, i - context)
                    end = min(len(lines), i + context + 1)
                    for j in range(start, end):
                        prefix = ">" if j == i else " "
                        results.append(f"{filepath}:{j + 1}:{prefix}{lines[j].rstrip()}")

                    if len(results) > head_limit + offset:
                        break

            if count_mode and match_count > 0:
                results.append(f"{filepath}:{match_count}")

            if len(results) > head_limit + offset:
                break

        if not results:
            return ToolOutput(content=f"No matches found for '{pattern}'")

        # Apply offset and head_limit
        if offset > 0:
            results = results[offset:]
        truncated = False
        if len(results) > head_limit:
            results = results[:head_limit]
            truncated = True

        output = "\n".join(results)
        if truncated:
            output += f"\n\n... (truncated to {head_limit} results)"

        return ToolOutput(content=output)


def _find_rg() -> str | None:
    """Find ripgrep binary."""
    import shutil
    return shutil.which("rg")
