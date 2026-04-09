"""NotebookEdit tool — edit Jupyter notebook cells."""

from __future__ import annotations

import json
import os
from typing import Any

from agent.tools import ToolOutput, ToolSpec


class NotebookEditTool:
    """Edit cells in Jupyter notebooks (.ipynb files)."""

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="NotebookEdit",
            description=(
                "Completely replaces the contents of a specific cell in a Jupyter "
                "notebook (.ipynb file) with new source.\n\n"
                "The notebook_path parameter must be an absolute path.\n"
                "The cell_number is 0-indexed.\n"
                "Use edit_mode=insert to add a new cell.\n"
                "Use edit_mode=delete to delete a cell."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "notebook_path": {
                        "type": "string",
                        "description": "Absolute path to the .ipynb file",
                    },
                    "new_source": {
                        "type": "string",
                        "description": "The new source for the cell",
                    },
                    "cell_id": {
                        "type": "string",
                        "description": "The ID of the cell to edit",
                    },
                    "cell_type": {
                        "type": "string",
                        "enum": ["code", "markdown"],
                        "description": "Cell type (code or markdown)",
                    },
                    "edit_mode": {
                        "type": "string",
                        "enum": ["replace", "insert", "delete"],
                        "description": "Edit mode (replace, insert, delete). Defaults to replace.",
                    },
                },
                "required": ["notebook_path", "new_source"],
            },
        )

    @property
    def is_read_only(self) -> bool:
        return False

    def validate_input(self, input: dict[str, Any]) -> str | None:
        path = input.get("notebook_path", "")
        if not path:
            return "notebook_path is required"
        if not os.path.isabs(path):
            return "notebook_path must be an absolute path"
        if not path.endswith(".ipynb"):
            return "notebook_path must end with .ipynb"
        mode = input.get("edit_mode", "replace")
        if mode == "insert" and not input.get("cell_type"):
            return "cell_type is required when using edit_mode=insert"
        return None

    async def execute(self, input: dict[str, Any]) -> ToolOutput:
        path = input["notebook_path"]
        new_source = input["new_source"]
        cell_id = input.get("cell_id")
        cell_type = input.get("cell_type")
        edit_mode = input.get("edit_mode", "replace")

        if not os.path.exists(path):
            if edit_mode != "insert":
                return ToolOutput(content=f"Notebook not found: {path}", is_error=True)
            # Create new notebook with one cell
            notebook = {
                "cells": [],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        else:
            try:
                with open(path) as f:
                    notebook = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                return ToolOutput(content=f"Error reading notebook: {exc}", is_error=True)

        cells = notebook.get("cells", [])

        # Find target cell
        target_idx = None
        if cell_id is not None:
            for i, cell in enumerate(cells):
                if cell.get("id") == cell_id:
                    target_idx = i
                    break
            if target_idx is None and edit_mode != "insert":
                return ToolOutput(content=f"Cell with id '{cell_id}' not found", is_error=True)

        # Execute edit mode
        if edit_mode == "delete":
            if target_idx is None:
                return ToolOutput(content="No cell found to delete", is_error=True)
            cells.pop(target_idx)
        elif edit_mode == "insert":
            new_cell = {
                "cell_type": cell_type or "code",
                "metadata": {},
                "source": new_source.split("\n"),
                "outputs": [] if (cell_type or "code") == "code" else [],
            }
            if cell_type != "code":
                new_cell.pop("outputs", None)
            insert_at = (target_idx + 1) if target_idx is not None else len(cells)
            cells.insert(insert_at, new_cell)
        else:  # replace
            if target_idx is None:
                if not cells:
                    return ToolOutput(content="No cells in notebook to replace", is_error=True)
                target_idx = 0
            cells[target_idx]["source"] = new_source.split("\n")
            if cell_type:
                cells[target_idx]["cell_type"] = cell_type

        notebook["cells"] = cells

        try:
            with open(path, "w") as f:
                json.dump(notebook, f, indent=1)
        except OSError as exc:
            return ToolOutput(content=f"Error writing notebook: {exc}", is_error=True)

        action = {"replace": "replaced", "insert": "inserted", "delete": "deleted"}[edit_mode]
        return ToolOutput(content=f"Cell {action} in {path}")
