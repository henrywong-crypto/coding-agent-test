"""Model picker — fuzzy model selection dialog."""

from __future__ import annotations

from agent.ui.fuzzy_picker import FuzzyPicker

# Available models
MODELS = [
    ("claude-sonnet-4-20250514", "Claude Sonnet 4"),
    ("claude-opus-4-20250514", "Claude Opus 4"),
    ("claude-haiku-4-5-20251001", "Claude Haiku 4.5"),
    ("claude-sonnet-4-6-20260407", "Claude Sonnet 4.6"),
    ("claude-opus-4-6-20260407", "Claude Opus 4.6"),
]


class ModelPicker(FuzzyPicker):
    """Model selection dialog using FuzzyPicker."""

    DEFAULT_CSS = FuzzyPicker.DEFAULT_CSS

    def __init__(self, **kwargs) -> None:
        super().__init__(items=MODELS, title="Select Model (Meta+P)", **kwargs)
