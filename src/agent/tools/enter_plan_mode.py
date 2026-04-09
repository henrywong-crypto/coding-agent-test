"""EnterPlanMode tool — switch to read-only planning mode."""

from __future__ import annotations

import os
import random
import string
from typing import Any

from agent.tools import ToolOutput, ToolSpec


def _random_name() -> str:
    words = ["bright", "calm", "swift", "warm", "cool", "deep", "keen", "bold",
             "light", "pure", "blue", "gold", "jade", "ruby", "sage", "dawn"]
    return "-".join(random.choices(words, k=3))


class EnterPlanModeTool:
    """Switch into plan mode for designing implementation approaches."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="EnterPlanMode",
            description=(
                "Use this tool proactively when you're about to start a non-trivial "
                "implementation task. Getting user sign-off on your approach before "
                "writing code prevents wasted effort and ensures alignment.\n\n"
                "This tool transitions you into plan mode where you can explore the "
                "codebase and design an implementation approach for user approval.\n\n"
                "In plan mode, you'll:\n"
                "1. Thoroughly explore the codebase using Glob, Grep, and Read tools\n"
                "2. Understand existing patterns and architecture\n"
                "3. Design an implementation approach\n"
                "4. Present your plan to the user for approval\n"
                "5. Exit plan mode with ExitPlanMode when ready to implement"
            ),
            input_schema={
                "type": "object",
                "properties": {},
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        # Create plan file
        plan_dir = os.path.expanduser("~/.claude/plans")
        os.makedirs(plan_dir, exist_ok=True)

        plan_name = _random_name()
        plan_path = os.path.join(plan_dir, f"{plan_name}.md")

        # Create empty plan file
        with open(plan_path, "w") as f:
            f.write(f"# Plan: {plan_name}\n\n")

        return ToolOutput(
            content=(
                f"Entered plan mode. Plan file: {plan_path}\n\n"
                "You are now in plan mode. In this mode:\n"
                "- Use Glob, Grep, and Read to explore the codebase\n"
                "- Write your plan to the plan file above\n"
                "- Use ExitPlanMode when your plan is ready for user approval\n"
                "- Do NOT use Edit, Write, Bash, or other mutating tools"
            )
        )
