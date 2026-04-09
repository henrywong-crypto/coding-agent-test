"""CronList tool — list all scheduled cron jobs."""

from __future__ import annotations

import json
import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec
from agent.tools.cron_create import DURABLE_PATH, _session_jobs


class CronListTool:
    """List all cron jobs scheduled via CronCreate."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="CronList",
            description=(
                "List all cron jobs scheduled via CronCreate, "
                "both durable and session-only."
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
        all_jobs = []

        # Session jobs
        for job in _session_jobs.values():
            all_jobs.append(job)

        # Durable jobs
        if os.path.exists(DURABLE_PATH):
            try:
                with open(DURABLE_PATH) as f:
                    durable = json.load(f)
                all_jobs.extend(durable)
            except (json.JSONDecodeError, OSError):
                pass

        if not all_jobs:
            return ToolOutput(content="No scheduled jobs.")

        lines = []
        for job in all_jobs:
            freq = "recurring" if job.get("recurring", True) else "one-shot"
            persist = "durable" if job.get("durable", False) else "session"
            lines.append(
                f"- {job['id']}: cron={job['cron']} ({freq}, {persist})\n"
                f"  prompt: {job['prompt'][:80]}{'...' if len(job['prompt']) > 80 else ''}"
            )

        return ToolOutput(content="\n".join(lines))
