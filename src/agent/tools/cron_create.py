"""CronCreate tool — schedule prompts for future execution."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

from agent.tools import ToolOutput, ToolSpec

# In-memory store for session-only jobs
_session_jobs: dict[str, dict[str, Any]] = {}
DURABLE_PATH = os.path.expanduser("~/.claude/scheduled_tasks.json")


class CronCreateTool:
    """Schedule a prompt to be enqueued at a future time."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="CronCreate",
            description=(
                "Schedule a prompt to be enqueued at a future time.\n\n"
                "Uses standard 5-field cron in the user's local timezone: "
                "minute hour day-of-month month day-of-week.\n\n"
                "- Use recurring: true (default) for repeating jobs\n"
                "- Use recurring: false for one-shot reminders\n"
                "- Use durable: true to persist across sessions\n"
                "- Recurring tasks auto-expire after 7 days\n\n"
                "Returns a job ID you can pass to CronDelete."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "cron": {
                        "type": "string",
                        "description": 'Standard 5-field cron expression (e.g. "*/5 * * * *")',
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The prompt to enqueue at each fire time",
                    },
                    "recurring": {
                        "type": "boolean",
                        "description": "true = fire on every cron match. false = fire once then auto-delete.",
                    },
                    "durable": {
                        "type": "boolean",
                        "description": "true = persist to disk and survive restarts. false = session-only.",
                    },
                },
                "required": ["cron", "prompt"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("cron", "").strip():
            return "cron expression is required"
        if not input.get("prompt", "").strip():
            return "prompt is required"
        # Basic cron validation: should have 5 fields
        fields = input["cron"].strip().split()
        if len(fields) != 5:
            return f"cron expression must have 5 fields, got {len(fields)}"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        job_id = str(uuid.uuid4())[:8]
        recurring = input.get("recurring", True)
        durable = input.get("durable", False)

        job = {
            "id": job_id,
            "cron": input["cron"],
            "prompt": input["prompt"],
            "recurring": recurring,
            "durable": durable,
        }

        if durable:
            # Save to disk
            os.makedirs(os.path.dirname(DURABLE_PATH), exist_ok=True)
            existing = []
            if os.path.exists(DURABLE_PATH):
                try:
                    with open(DURABLE_PATH) as f:
                        existing = json.load(f)
                except (json.JSONDecodeError, OSError):
                    existing = []
            existing.append(job)
            with open(DURABLE_PATH, "w") as f:
                json.dump(existing, f, indent=2)
        else:
            _session_jobs[job_id] = job

        freq = "recurring" if recurring else "one-shot"
        persist = "durable" if durable else "session-only"
        return ToolOutput(
            content=f"Scheduled {freq} ({persist}) job {job_id}: cron={input['cron']}"
        )
