"""Tool protocol, spec, and output types."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

# Default max chars for a single tool result (matches Claude Code's 50k)
DEFAULT_MAX_RESULT_CHARS = 50_000


@dataclass(slots=True)
class ToolSpec:
    """Schema sent to the Anthropic API as a tool definition."""

    name: str
    description: str
    input_schema: dict[str, Any]
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(slots=True)
class ToolOutput:
    """What a tool execution returns."""

    content: str
    is_error: bool = False


@runtime_checkable
class Tool(Protocol):
    """Interface every tool must satisfy."""

    @property
    def spec(self) -> ToolSpec: ...

    @property
    def is_read_only(self) -> bool:
        """True if this tool never mutates state (safe to run concurrently)."""
        ...

    async def execute(self, input: dict[str, Any]) -> ToolOutput: ...

    def validate_input(self, input: dict[str, Any]) -> str | None:
        """Validate tool input before execution.

        Returns an error message string if validation fails, None if valid.
        Called by executor before execute()/stream_execute().
        """
        return None

    def check_permissions(self, input: dict[str, Any], context: Any) -> Any:
        """Check if this tool call is allowed. Returns PermissionResult or None.

        Default: returns None (no tool-specific permission check).
        Tools override this for path validation, dangerous command detection, etc.
        """
        return None

    def get_permission_content(self, input: dict[str, Any]) -> str:
        """Extract the relevant content for permission rule matching.

        For bash: the command string
        For file tools: the file path
        Default: empty string
        """
        return ""


@runtime_checkable
class StreamingTool(Tool, Protocol):
    """Optional extension: tool that yields progress updates during execution.

    Like Claude Code's StreamingToolExecutor — tools can report progress
    before their final result.
    """

    async def stream_execute(self, input: dict[str, Any]) -> AsyncIterator[str | ToolOutput]:
        """Yield progress strings, then a final ToolOutput.

        Example:
            async def stream_execute(self, input):
                yield "Starting compilation..."
                yield "Compiling 50%..."
                yield ToolOutput(content="Build succeeded")
        """
        ...
