"""AskUserQuestion tool — ask the user a question during execution."""

from __future__ import annotations

import json
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class AskUserQuestionTool:
    """Ask the user questions during execution."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="AskUserQuestion",
            description=(
                "Use this tool when you need to ask the user questions during execution.\n\n"
                "This allows you to:\n"
                "1. Gather user preferences or requirements\n"
                "2. Clarify ambiguous instructions\n"
                "3. Get decisions on implementation choices\n"
                "4. Offer choices to the user about what direction to take\n\n"
                "Usage notes:\n"
                "- Users will always be able to select 'Other' to provide custom input\n"
                "- Use multiSelect: true to allow multiple answers\n"
                "- If you recommend a specific option, make that the first option"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "description": "Questions to ask the user (1-4 questions)",
                        "minItems": 1,
                        "maxItems": 4,
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": {
                                    "type": "string",
                                    "description": "The question to ask",
                                },
                                "header": {
                                    "type": "string",
                                    "description": "Short label (max 12 chars)",
                                },
                                "options": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 4,
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {
                                                "type": "string",
                                                "description": "Display text for this option",
                                            },
                                            "description": {
                                                "type": "string",
                                                "description": "Explanation of what this option means",
                                            },
                                        },
                                        "required": ["label", "description"],
                                    },
                                },
                                "multiSelect": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": "Allow multiple answers",
                                },
                            },
                            "required": ["question", "header", "options", "multiSelect"],
                        },
                    },
                },
                "required": ["questions"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return True

    def validate_input(self, input: dict[str, Any]) -> str | None:
        questions = input.get("questions")
        if not questions or not isinstance(questions, list):
            return "questions is required and must be a list"
        if len(questions) < 1 or len(questions) > 4:
            return "must have 1-4 questions"
        for q in questions:
            if not q.get("question"):
                return "each question must have a 'question' field"
            if not q.get("options") or len(q["options"]) < 2:
                return "each question must have at least 2 options"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        """Present questions to user and collect answers.

        In a full TUI implementation, this would render an interactive dialog.
        For now, we present the questions as text and return formatted for
        the model to process user input on the next turn.
        """
        questions = input["questions"]
        parts = []

        for i, q in enumerate(questions, 1):
            parts.append(f"**Question {i}**: {q['question']}")
            if q.get("header"):
                parts.append(f"  [{q['header']}]")

            for j, opt in enumerate(q.get("options", []), 1):
                desc = f" — {opt['description']}" if opt.get("description") else ""
                parts.append(f"  {j}. {opt['label']}{desc}")

            multi = " (select multiple)" if q.get("multiSelect") else ""
            parts.append(f"  Other: provide custom input{multi}")
            parts.append("")

        return ToolOutput(
            content=(
                "Please answer the following:\n\n"
                + "\n".join(parts)
                + "\n(Awaiting user response...)"
            )
        )
