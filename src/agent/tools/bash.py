"""Bash tool — execute shell commands.

Matches Claude Code's Bash tool: runs commands in a subprocess with timeout,
captures stdout+stderr, returns exit code. Supports streaming for long-running
commands.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from agent.tools import StreamingTool, ToolOutput, ToolSpec

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 120  # seconds
MAX_TIMEOUT = 600  # 10 minutes


class BashTool:
    """Execute shell commands via subprocess."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="bash",
            description=(
                "Executes a given bash command and returns its output.\n\n"
                "The working directory persists between commands, but shell state does not. "
                "The shell environment is initialized from the user's profile (bash or zsh).\n\n"
                "IMPORTANT: Avoid using this tool to run `find`, `grep`, `cat`, `head`, `tail`, `sed`, `awk`, or `echo` "
                "commands, unless explicitly instructed or after you have verified that a dedicated tool cannot accomplish "
                "your task. Instead, use the appropriate dedicated tool as this will provide a much better experience for the user:\n\n"
                " - File search: Use Glob (NOT find or ls)\n"
                " - Content search: Use Grep (NOT grep or rg)\n"
                " - Read files: Use Read (NOT cat/head/tail)\n"
                " - Edit files: Use Edit (NOT sed/awk)\n"
                " - Write files: Use Write (NOT echo >/cat <<EOF)\n"
                " - Communication: Output text directly (NOT echo/printf)\n"
                "While the Bash tool can do similar things, it\u2019s better to use the built-in tools as they provide a "
                "better user experience and make it easier to review tool calls and give permission.\n\n"
                "# Instructions\n"
                " - If your command will create new directories or files, first use this tool to run `ls` to verify "
                "the parent directory exists and is the correct location.\n"
                " - Always quote file paths that contain spaces with double quotes in your command "
                '(e.g., cd "path with spaces/file.txt")\n'
                " - Try to maintain your current working directory throughout the session by using absolute paths "
                "and avoiding usage of `cd`. You may use `cd` if the User explicitly requests it.\n"
                " - You may specify an optional timeout in milliseconds (up to 600000ms / 10 minutes). "
                "By default, your command will timeout after 120000ms (2 minutes).\n"
                " - You can use the `run_in_background` parameter to run the command in the background. "
                "Only use this if you don't need the result immediately and are OK being notified when the command completes later.\n"
                " - When issuing multiple commands:\n"
                "  - If the commands are independent and can run in parallel, make multiple Bash tool calls in a single message.\n"
                "  - If the commands depend on each other and must run sequentially, use a single Bash call with '&&' to chain them together.\n"
                "  - Use ';' only when you need to run commands sequentially but don't care if earlier commands fail.\n"
                "  - DO NOT use newlines to separate commands (newlines are ok in quoted strings).\n"
                " - For git commands:\n"
                "  - Prefer to create a new commit rather than amending an existing commit.\n"
                "  - Before running destructive operations (e.g., git reset --hard, git push --force, git checkout --), "
                "consider whether there is a safer alternative. Only use destructive operations when truly the best approach.\n"
                "  - Never skip hooks (--no-verify) or bypass signing (--no-gpg-sign) unless the user has explicitly asked for it.\n"
                " - Avoid unnecessary `sleep` commands:\n"
                "  - Do not sleep between commands that can run immediately \u2014 just run them.\n"
                "  - If your command is long running, use `run_in_background`. No sleep needed.\n"
                "  - Do not retry failing commands in a sleep loop \u2014 diagnose the root cause.\n"
                "  - If you must sleep, keep the duration short (1-5 seconds) to avoid blocking the user."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    },
                    "description": {
                        "type": "string",
                        "description": (
                            "Clear, concise description of what this command does in active voice. "
                            "For simple commands keep it brief (5-10 words). "
                            "For complex commands add enough context to clarify what it does."
                        ),
                    },
                    "timeout": {
                        "type": "number",
                        "description": f"Optional timeout in milliseconds (max {MAX_TIMEOUT * 1000})",
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": "Set to true to run this command in the background.",
                    },
                },
                "required": ["command"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False  # Commands can mutate filesystem

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        """Check bash command for dangerous patterns."""
        from agent.permissions_bash import check_bash_permission
        command = input.get("command", "")
        if not command.strip():
            return None
        return check_bash_permission(command, context)

    def get_permission_content(self, input: dict[str, Any]) -> str:
        return input.get("command", "")

    def validate_input(self, input: dict[str, Any]) -> str | None:
        command = input.get("command", "")
        if not command.strip():
            return "command is required"
        timeout = input.get("timeout", DEFAULT_TIMEOUT)
        if isinstance(timeout, (int, float)) and timeout > MAX_TIMEOUT:
            return f"timeout cannot exceed {MAX_TIMEOUT} seconds"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        command = input.get("command", "")
        if not command.strip():
            return ToolOutput(content="Error: empty command", is_error=True)

        # Timeout: accept milliseconds (Claude Code format) or seconds
        raw_timeout = input.get("timeout", DEFAULT_TIMEOUT)
        if isinstance(raw_timeout, (int, float)) and raw_timeout > MAX_TIMEOUT:
            # Likely milliseconds
            timeout = min(raw_timeout / 1000, MAX_TIMEOUT)
        else:
            timeout = min(raw_timeout, MAX_TIMEOUT) if isinstance(raw_timeout, (int, float)) else DEFAULT_TIMEOUT

        run_bg = input.get("run_in_background", False)

        if run_bg:
            return await self._run_background(command, timeout)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=os.getcwd(),
                env={**os.environ},
            )

            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return ToolOutput(
                    content=f"Command timed out after {timeout}s",
                    is_error=True,
                )

            output = stdout.decode("utf-8", errors="replace") if stdout else ""
            exit_code = proc.returncode or 0

            if exit_code != 0:
                result = f"{output}\nExit code: {exit_code}" if output else f"Exit code: {exit_code}"
                return ToolOutput(content=result, is_error=True)

            return ToolOutput(content=output if output else "(no output)")

        except Exception as exc:
            return ToolOutput(content=f"Error executing command: {exc}", is_error=True)

    async def stream_execute(self, input: dict[str, Any]) -> AsyncIterator[str | ToolOutput]:
        """Stream output line-by-line for long-running commands."""
        command = input.get("command", "")
        if not command.strip():
            yield ToolOutput(content="Error: empty command", is_error=True)
            return

        timeout = min(input.get("timeout", DEFAULT_TIMEOUT), MAX_TIMEOUT)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=os.getcwd(),
                env={**os.environ},
            )

            output_lines: list[str] = []

            try:
                async with asyncio.timeout(timeout):
                    assert proc.stdout is not None
                    async for line in proc.stdout:
                        decoded = line.decode("utf-8", errors="replace")
                        output_lines.append(decoded)
                        yield decoded.rstrip("\n")
            except TimeoutError:
                proc.kill()
                await proc.wait()
                yield ToolOutput(content="Command timed out", is_error=True)
                return

            await proc.wait()
            full_output = "".join(output_lines)
            exit_code = proc.returncode or 0

            if exit_code != 0:
                result = f"{full_output}\nExit code: {exit_code}" if full_output else f"Exit code: {exit_code}"
                yield ToolOutput(content=result, is_error=True)
            else:
                yield ToolOutput(content=full_output if full_output else "(no output)")

        except Exception as exc:
            yield ToolOutput(content=f"Error: {exc}", is_error=True)

    async def _run_background(self, command: str, timeout: float) -> ToolOutput:
        """Run command in background, return task ID immediately."""
        import tempfile

        task_id = f"bash-{id(command)}"
        output_file = os.path.join(tempfile.gettempdir(), f"{task_id}.out")

        async def _bg():
            try:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    cwd=os.getcwd(),
                    env={**os.environ},
                )
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
                output = stdout.decode("utf-8", errors="replace") if stdout else ""
                with open(output_file, "w") as f:
                    f.write(output)
            except Exception as exc:
                with open(output_file, "w") as f:
                    f.write(f"Error: {exc}")

        asyncio.get_event_loop().create_task(_bg())
        return ToolOutput(
            content=f"Background task started: {task_id}\nOutput will be saved to: {output_file}"
        )
