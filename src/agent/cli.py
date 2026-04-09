"""CLI entry point — launches the Textual UI or falls back to REPL."""

from __future__ import annotations

import argparse
import asyncio
import sys

import anthropic

from agent.config import load_settings
from agent.conversation import ConversationEngine
from agent.events import (
    AgentDone,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolResult,
    TurnComplete,
)
from agent.history import add_to_history
from agent.lua_hooks import LuaHooks
from agent.memory import load_claude_md
from agent.prompts import DEFAULT_SYSTEM_PROMPT
from agent.tools.agent_tool import AgentTool
from agent.tools.ask_user import AskUserQuestionTool
from agent.tools.bash import BashTool
from agent.tools.cron_create import CronCreateTool
from agent.tools.cron_delete import CronDeleteTool
from agent.tools.cron_list import CronListTool
from agent.tools.edit import EditTool
from agent.tools.enter_plan_mode import EnterPlanModeTool
from agent.tools.exit_plan_mode import ExitPlanModeTool
from agent.tools.glob_tool import GlobTool
from agent.tools.grep import GrepTool
from agent.tools.lua_edit import LuaEditTool
from agent.tools.notebook_edit import NotebookEditTool
from agent.tools.read import ReadTool
from agent.tools.registry import ToolRegistry
from agent.tools.send_message import SendMessageTool
from agent.tools.sleep_tool import SleepTool
from agent.tools.task_create import TaskCreateTool
from agent.tools.task_get import TaskGetTool
from agent.tools.task_list import TaskListTool
from agent.tools.task_update import TaskUpdateTool
from agent.tools.todo_write import TodoWriteTool
from agent.tools.web_fetch import WebFetchTool
from agent.tools.web_search import WebSearchTool
from agent.tools.write import WriteTool

__version__ = "0.1.0"


def _build_registry(hooks: LuaHooks | None = None) -> ToolRegistry:
    registry = ToolRegistry()

    # Core coding tools
    registry.register(BashTool())
    registry.register(ReadTool())
    registry.register(WriteTool())
    registry.register(EditTool())
    registry.register(GlobTool())
    registry.register(GrepTool())

    # Task management
    registry.register(TaskCreateTool())
    registry.register(TaskGetTool())
    registry.register(TaskUpdateTool())
    registry.register(TaskListTool())
    registry.register(TodoWriteTool())

    # Web tools
    registry.register(WebFetchTool())
    registry.register(WebSearchTool())

    # Agent / multi-agent
    registry.register(AgentTool())
    registry.register(SendMessageTool())

    # Plan mode
    registry.register(EnterPlanModeTool())
    registry.register(ExitPlanModeTool())

    # Cron / scheduling
    registry.register(CronCreateTool())
    registry.register(CronDeleteTool())
    registry.register(CronListTool())

    # Utilities
    registry.register(AskUserQuestionTool())
    registry.register(NotebookEditTool())
    registry.register(SleepTool())

    # Self-improvement tool
    lua_edit = LuaEditTool()
    if hooks is not None:
        lua_edit._hooks_ref = hooks
    registry.register(lua_edit)

    return registry


def _build_system_prompt(
    base: str = DEFAULT_SYSTEM_PROMPT,
    append: str = "",
    override: str = "",
) -> str:
    """Build system prompt with CLAUDE.md and optional overrides."""
    if override:
        prompt = override
    else:
        prompt = base

    # Load CLAUDE.md
    claude_md = load_claude_md()
    if claude_md:
        prompt += f"\n\n# Project Instructions (CLAUDE.md)\n\n{claude_md}"

    if append:
        prompt += f"\n\n{append}"

    return prompt


async def _repl(model: str = "", system_prompt: str = "", max_turns: int = 0) -> None:
    """Interactive REPL using ConversationEngine."""
    client = anthropic.AsyncAnthropic()
    hooks = LuaHooks()
    tools = _build_registry(hooks if hooks.available else None)

    prompt_text = system_prompt or _build_system_prompt()

    engine = ConversationEngine(
        system_prompt=prompt_text,
        model=model or "claude-sonnet-4-20250514",
        tools=tools,
        hooks=hooks if hooks.available else None,
        max_turns=max_turns or None,
    )

    if hooks.available:
        loaded = [str(p) for p in hooks.loaded_paths]
        print(f"[Lua hooks loaded: {', '.join(loaded) or 'none'}]")

    print("Coding Agent v0.1.0 — type /quit to exit\n")

    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt in ("/quit", "/exit", "/q"):
            print("Bye!")
            break
        if prompt == "/usage":
            print(
                f"Tokens — in: {engine.total_input_tokens}, "
                f"out: {engine.total_output_tokens}, "
                f"turns: {engine.turn}, "
                f"messages: {len(engine.messages)}"
            )
            continue
        if prompt == "/reset":
            engine.reset()
            print("[Conversation reset]")
            continue
        if prompt.startswith("/hooks "):
            path = prompt.split(maxsplit=1)[1]
            if hooks.available:
                hooks.reload(path)
                print(f"[Hooks reloaded from {path}]")
            else:
                print("[Lua not available]")
            continue
        if prompt.startswith("/save"):
            name = prompt.split(maxsplit=1)[1].strip() if " " in prompt else "default"
            path = engine.save(name)
            print(f"[Session saved: {path}]")
            continue
        if prompt.startswith("/load"):
            name = prompt.split(maxsplit=1)[1].strip() if " " in prompt else "default"
            try:
                engine = ConversationEngine.load(name, tools=tools, hooks=hooks)
                print(f"[Session loaded: {name} ({len(engine.messages)} messages)]")
            except FileNotFoundError:
                print(f"[Session not found: {name}]")
            continue
        if prompt == "/sessions":
            names = ConversationEngine.list_sessions()
            print(f"[Sessions: {', '.join(names) or 'none'}]")
            continue

        # Run prompt through engine
        add_to_history(prompt)
        async for event in engine.submit(prompt, client):
            match event:
                case ModelStart(turn=turn):
                    print(f"\n--- Turn {turn} ---", flush=True)
                case TextDelta(text=text):
                    print(text, end="", flush=True)
                case ThinkingDelta(text=text):
                    print(f"\033[2m{text}\033[0m", end="", flush=True)
                case ToolCallStart(name=name, input=inp):
                    print(f"\n> Tool: {name}({inp})", flush=True)
                case ToolResult(name=name, output=output, is_error=is_error):
                    prefix = "ERROR" if is_error else "Result"
                    display = output[:500] + "..." if len(output) > 500 else output
                    print(f"  {prefix} [{name}]: {display}", flush=True)
                case TurnComplete(has_tool_calls=has_tools):
                    pass
                case AgentDone(reason=reason, final_text=_):
                    print(f"\n[Done: {reason}]", flush=True)


def _launch_tui(model: str = "", system_prompt: str = "") -> None:
    """Launch the Textual UI."""
    from agent.ui.app import AgentApp

    hooks = LuaHooks()
    tools = _build_registry(hooks if hooks.available else None)

    prompt_text = system_prompt or _build_system_prompt()

    app = AgentApp(
        tools=tools,
        hooks=hooks if hooks.available else None,
        model=model or "claude-sonnet-4-20250514",
        system_prompt=prompt_text,
    )
    app.run()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description="AI coding agent powered by Claude",
    )
    parser.add_argument("--version", "-v", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--model", type=str, help="Model to use (e.g., claude-sonnet-4-20250514)")
    parser.add_argument("--print", "-p", dest="pipe_mode", action="store_true",
                        help="Non-interactive pipe mode")
    parser.add_argument("--system-prompt", type=str, help="Custom system prompt (replaces default)")
    parser.add_argument("--append-system-prompt", type=str, help="Append to default system prompt")
    parser.add_argument("--max-turns", type=int, default=0, help="Maximum conversation turns")
    parser.add_argument("--dangerously-skip-permissions", action="store_true",
                        help="Skip all permission checks")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--repl", action="store_true", help="Use REPL mode instead of TUI")
    parser.add_argument("prompt", nargs="?", help="Initial prompt (for pipe mode)")
    return parser.parse_args()


def main() -> None:
    """Entry point — TUI by default, --repl for fallback REPL."""
    args = _parse_args()
    settings = load_settings()

    if args.debug:
        import logging
        logging.basicConfig(level=logging.DEBUG)

    model = args.model or settings.model

    # Build system prompt
    system_prompt = _build_system_prompt(
        override=args.system_prompt or "",
        append=args.append_system_prompt or "",
    )

    if args.repl or args.pipe_mode:
        asyncio.run(_repl(model=model, system_prompt=system_prompt, max_turns=args.max_turns))
    else:
        _launch_tui(model=model, system_prompt=system_prompt)


if __name__ == "__main__":
    main()
