"""CronDelete tool — cancel a scheduled job."""

from __future__ import annotations

import json
import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec
from agent.tools.cron_create import DURABLE_PATH, _session_jobs


class CronDeleteTool:
    """Cancel a cron job previously scheduled with CronCreate."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="CronDelete",
            description=(
                "Cancel a cron job previously scheduled with CronCreate.\n"
                "Removes it from disk (durable) or session store (session-only)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Job ID returned by CronCreate",
                    },
                },
                "required": ["id"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("id", "").strip():
            return "id is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        job_id = input["id"]

        # Check session jobs
        if job_id in _session_jobs:
            del _session_jobs[job_id]
            return ToolOutput(content=f"Deleted session job {job_id}")

        # Check durable jobs
        if os.path.exists(DURABLE_PATH):
            try:
                with open(DURABLE_PATH) as f:
                    jobs = json.load(f)
                before = len(jobs)
                jobs = [j for j in jobs if j.get("id") != job_id]
                if len(jobs) < before:
                    with open(DURABLE_PATH, "w") as f:
                        json.dump(jobs, f, indent=2)
                    return ToolOutput(content=f"Deleted durable job {job_id}")
            except (json.JSONDecodeError, OSError):
                pass

        return ToolOutput(content=f"Job {job_id} not found", is_error=True)
