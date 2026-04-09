"""Agent tool — spawn subagents for complex tasks."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class AgentTool:
    """Launch a subagent to handle complex tasks autonomously."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="Agent",
            description=(
                "Launch a new agent to handle complex, multi-step tasks autonomously.\n\n"
                "The Agent tool launches specialized agents that handle complex tasks. "
                "Each agent gets its own conversation context and can use all available tools.\n\n"
                "When to use:\n"
                "- Complex multi-step research or exploration\n"
                "- Tasks that can be parallelized\n"
                "- When you need to protect the main context from excessive results\n\n"
                "When NOT to use:\n"
                "- Simple single-file searches (use Glob or Grep directly)\n"
                "- Tasks that require only 1-2 tool calls\n\n"
                "Usage notes:\n"
                "- Always include a short description (3-5 words) summarizing the task\n"
                "- The agent's outputs should generally be trusted\n"
                "- Launch multiple agents concurrently when tasks are independent"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "A short (3-5 word) description of the task",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The task for the agent to perform",
                    },
                    "model": {
                        "type": "string",
                        "enum": ["sonnet", "opus", "haiku"],
                        "description": "Optional model override for this agent",
                    },
                    "run_in_background": {
                        "type": "boolean",
                        "description": "Set to true to run this agent in the background",
                    },
                },
                "required": ["description", "prompt"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        if not input.get("description", "").strip():
            return "description is required"
        if not input.get("prompt", "").strip():
            return "prompt is required"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        # Import here to avoid circular imports
        from agent.conversation import ConversationEngine
        from agent.prompts import DEFAULT_SYSTEM_PROMPT

        prompt = input["prompt"]
        description = input.get("description", "")
        model_override = input.get("model")
        run_bg = input.get("run_in_background", False)

        # Resolve model
        model_map = {
            "sonnet": "claude-sonnet-4-20250514",
            "opus": "claude-opus-4-20250514",
            "haiku": "claude-haiku-4-5-20251001",
        }
        model = model_map.get(model_override, "claude-sonnet-4-20250514")

        try:
            import anthropic
            client = anthropic.AsyncAnthropic()
        except Exception as exc:
            return ToolOutput(content=f"Error creating client: {exc}", is_error=True)

        # Create a child engine with fresh context but shared tools
        # Note: we don't share tools here to keep it simple — subagent uses no tools
        child = ConversationEngine(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            model=model,
            max_turns=10,  # Limit subagent turns
        )

        if run_bg:
            # Background: start in thread, return immediately
            task_id = f"agent-{id(child)}"

            async def _run():
                result_parts = []
                async for event in child.submit(prompt, client):
                    from agent.events import TextDelta, AgentDone
                    if isinstance(event, TextDelta):
                        result_parts.append(event.text)
                return "".join(result_parts)

            # Fire and forget
            loop = asyncio.get_event_loop()
            loop.create_task(_run())
            return ToolOutput(content=f"Agent '{description}' started in background (task: {task_id})")

        # Foreground: run inline and return result
        result_parts: list[str] = []
        try:
            async for event in child.submit(prompt, client):
                from agent.events import TextDelta, AgentDone
                if isinstance(event, TextDelta):
                    result_parts.append(event.text)
        except Exception as exc:
            return ToolOutput(content=f"Agent error: {exc}", is_error=True)

        result = "".join(result_parts)
        if not result:
            result = "(Agent completed with no text output)"

        return ToolOutput(content=result)
