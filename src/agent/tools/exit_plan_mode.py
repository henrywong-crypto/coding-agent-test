"""ExitPlanMode tool — exit plan mode and request user approval."""

from __future__ import annotations

import glob
import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class ExitPlanModeTool:
    """Exit plan mode and present plan for user approval."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="ExitPlanMode",
            description=(
                "Use this tool when you are in plan mode and have finished writing "
                "your plan to the plan file and are ready for user approval.\n\n"
                "This tool reads the plan from the file you wrote and signals "
                "that you're done planning and ready for the user to review.\n\n"
                "IMPORTANT: Only use this tool when the task requires planning "
                "the implementation steps of a task that requires writing code."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "allowedPrompts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {
                                    "type": "string",
                                    "enum": ["Bash"],
                                    "description": "The tool this prompt applies to",
                                },
                                "prompt": {
                                    "type": "string",
                                    "description": "Semantic description of the action",
                                },
                            },
                            "required": ["tool", "prompt"],
                        },
                        "description": "Prompt-based permissions needed to implement the plan",
                    },
                },
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        plan_dir = os.path.expanduser("~/.claude/plans")

        # Find the most recent plan file
        plan_files = sorted(
            glob.glob(os.path.join(plan_dir, "*.md")),
            key=os.path.getmtime,
            reverse=True,
        )

        if not plan_files:
            return ToolOutput(content="No plan file found. Did you enter plan mode first?", is_error=True)

        plan_path = plan_files[0]
        try:
            with open(plan_path) as f:
                plan_content = f.read()
        except Exception as exc:
            return ToolOutput(content=f"Error reading plan: {exc}", is_error=True)

        if len(plan_content.strip()) < 20:
            return ToolOutput(
                content="Plan file appears empty. Write your plan before exiting plan mode.",
                is_error=True,
            )

        return ToolOutput(
            content=(
                f"Exited plan mode. Plan ready for review:\n\n"
                f"{plan_content}\n\n"
                f"Plan file: {plan_path}"
            )
        )
