"""Sleep tool — wait for a specified duration."""

from __future__ import annotations

import asyncio
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class SleepTool:
    """Wait for a specified number of seconds."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="Sleep",
            description=(
                "Wait for a specified number of seconds.\n"
                "Interruptible via Ctrl+C."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "duration": {
                        "type": "number",
                        "description": "Number of seconds to wait",
                    },
                },
                "required": ["duration"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def validate_input(self, input: dict[str, Any]) -> str | None:
        duration = input.get("duration")
        if duration is None:
            return "duration is required"
        if not isinstance(duration, (int, float)) or duration < 0:
            return "duration must be a non-negative number"
        if duration > 600:
            return "duration must not exceed 600 seconds (10 minutes)"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        duration = input["duration"]
        try:
            await asyncio.sleep(duration)
        except asyncio.CancelledError:
            return ToolOutput(content=f"Sleep interrupted after requesting {duration}s")
        return ToolOutput(content=f"Slept for {duration} seconds")
