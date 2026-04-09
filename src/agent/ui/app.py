"""Main Textual App — layout, mode switching, agent worker.

Modes:
  - LIVE: ChatPanel renders all events, InputArea visible, auto-scroll
  - TIME MACHINE: ChatPanel renders events[0:cursor], ScrubBar visible

Same ChatPanel, same renderers — different data slice.
"""

from __future__ import annotations

import os
import time

import anthropic
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import Static

from agent.conversation import ConversationEngine
from agent.events import AgentDone, PermissionRequest
from agent.lua_hooks import LuaHooks
from agent.permissions import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    check_permission,
    load_rules_from_settings,
    save_rule_to_settings,
)
from agent.prompts import DEFAULT_SYSTEM_PROMPT
from agent.tools.registry import ToolRegistry
from agent.ui.chat import ChatPanel
from agent.ui.event_log import EventLog
from agent.ui.input_area import InputArea
from agent.ui.messages import render_user_prompt
from agent.ui.permission_dialog import PermissionDialog
from agent.ui.scrub_bar import ScrubBar
from agent.ui.status import StatusBar
from agent.ui.tool_progress_panel import ToolProgressPanel


def _copy_to_clipboard(text: str) -> None:
    """Copy text to system clipboard. Works on macOS, Linux, WSL."""
    import base64
    import shutil
    import subprocess
    import sys

    # Try native clipboard tools first
    if sys.platform == "darwin":
        try:
            subprocess.run(["pbcopy"], input=text, text=True, check=True)
            return
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    else:
        for cmd in ("xclip -selection clipboard", "xsel --clipboard --input", "wl-copy"):
            parts = cmd.split()
            if shutil.which(parts[0]):
                try:
                    subprocess.run(parts, input=text, text=True, check=True)
                    return
                except subprocess.CalledProcessError:
                    pass

    # Fallback: OSC 52 escape sequence (works in most modern terminals)
    b64 = base64.b64encode(text.encode()).decode()
    sys.stdout.write(f"\033]52;c;{b64}\a")
    sys.stdout.flush()


class AgentApp(App):
    """Textual app for the coding agent — Claude Code parity + Time Machine."""

    CSS_PATH = "app.tcss"
    TITLE = "Coding Agent"

    BINDINGS = [
        Binding("ctrl+i", "toggle_time_machine", "Time Machine", show=True),
        Binding("ctrl+y", "copy_last", "Copy", show=True),
        Binding("ctrl+l", "redraw_screen", "Redraw", show=True),
        Binding("ctrl+c", "handle_ctrl_c", "Interrupt/Quit", show=True),
        Binding("ctrl+d", "quit", "Quit", show=False),
        Binding("ctrl+o", "toggle_thinking", "Expand Thinking", show=False),
        Binding("ctrl+r", "history_search", "History Search", show=False),
        Binding("escape", "handle_escape", "Cancel/Back", show=False),
        Binding("shift+tab", "cycle_mode", "Cycle Mode", show=False),
        # Claude Code parity keybindings
        Binding("meta+o", "toggle_fast_mode", "Fast Mode", show=False),
        Binding("meta+t", "toggle_thinking_mode", "Thinking", show=False),
        Binding("meta+p", "open_model_picker", "Models", show=False),
        Binding("ctrl+shift+p", "command_palette", "Commands", show=False),
    ]

    def __init__(
        self,
        *,
        tools: ToolRegistry | None = None,
        hooks: LuaHooks | None = None,
        client: anthropic.AsyncAnthropic | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        model: str = "claude-sonnet-4-20250514",
        max_turns: int = 100,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.event_log = EventLog()
        self.client = client
        self.model = model
        self.max_turns = max_turns
        self.hooks = hooks

        # Permission context
        self.permission_mode = PermissionMode.DEFAULT
        self.permission_context = PermissionContext(mode=self.permission_mode)

        # Permission dialog synchronization
        self.hooks = hooks

        # ConversationEngine — holds messages across prompts
        # Like Claude Code's QueryEngine.mutableMessages
        self._engine = ConversationEngine(
            system_prompt=system_prompt,
            model=model,
            tools=tools,
            hooks=hooks,
            max_turns=max_turns,
        )
        self._time_machine_active = False
        self._agent_running = False
        self._prompt_count = 0
        self._last_ctrl_c: float = 0.0
        self._thinking_expanded: bool = False
        self._text_buf: list[str] = []

        # Session ID for this process
        import uuid
        self._session_id = str(uuid.uuid4())

        # Link session ID to history module
        from agent.history import set_session_id
        set_session_id(self._session_id)

        # Central session database — directory-agnostic
        from agent.session_db import SessionDB
        self._session_db = SessionDB()

        # Persistent memory — MEMORY.md + USER.md
        from agent.memory_store import MemoryStore
        self._memory_store = MemoryStore()
        self._memory_store.load_from_disk()

        # Register memory tool
        from agent.tools.memory import MemoryTool
        memory_tool = MemoryTool(self._memory_store)
        self._engine.tools.register(memory_tool)

        # Inject memory into system prompt (frozen snapshot)
        self._engine.inject_memory(self._memory_store)

        # Register this session in the DB
        self._session_db.create_session(
            self._session_id,
            cwd=os.getcwd(),
            model=self.model,
        )

    def compose(self) -> ComposeResult:
        yield ChatPanel(id="chat-panel")
        yield ToolProgressPanel(id="tool-progress")
        yield StatusBar(max_turns=self.max_turns, id="status-bar")
        yield ScrubBar(id="scrub-bar")
        yield InputArea(id="input-area")

    def on_mount(self) -> None:
        self.title = f"Coding Agent — {self.model}"
        self._refresh_status()
        self.query_one("#input-area", InputArea).focus()

    # ----- Input handling -----

    @on(InputArea.PromptSubmitted)
    def _on_prompt_submitted(self, event: InputArea.PromptSubmitted) -> None:
        if self._time_machine_active:
            return
        prompt = event.text
        self._prompt_count += 1
        # Store message in DB
        import json as _json
        content_json = _json.dumps([{"type": "text", "text": prompt}])
        self._session_db.append_message(self._session_id, "user", content_json)
        self._session_db.update_session(
            self._session_id,
            last_prompt=prompt[:80],
            message_count=self._engine.turn * 2 + 1,
        )
        # Render the user prompt in the chat
        chat = self.query_one("#chat-panel", ChatPanel)
        from textual.widgets import Static
        chat.mount(Static(render_user_prompt(prompt), id=f"user-prompt-{self._prompt_count}", classes="user-msg"))
        chat.scroll_end(animate=False)
        # Run the agent loop
        self._run_agent(prompt)

    @on(InputArea.SlashCommand)
    def _on_slash_command(self, event: InputArea.SlashCommand) -> None:
        cmd, args = event.command, event.args
        if cmd == "quit":
            self.exit()
        elif cmd == "clear":
            self.action_clear_chat()
        elif cmd == "model":
            if args:
                self.model = args.strip()
                self._engine.model = self.model
                self.title = f"Coding Agent — {self.model}"
                self._notify(f"Model set to {self.model}")
            else:
                self._notify(f"Current model: {self.model}")
        elif cmd == "usage":
            e = self._engine
            self._notify(
                f"Tokens — in: {e.total_input_tokens}, "
                f"out: {e.total_output_tokens}, "
                f"turns: {e.turn}"
            )
        elif cmd == "hooks":
            if self.hooks and self.hooks.available:
                if args:
                    self.hooks.reload(args.strip())
                else:
                    self.hooks.reload_all()
                self._notify("Lua hooks reloaded")
            else:
                self._notify("Lua hooks not available")
        elif cmd == "reset":
            self._engine.reset()
            self.event_log.clear()
            self.query_one("#chat-panel", ChatPanel).clear()
            self._refresh_status()
            self._notify("Conversation reset")
        elif cmd == "inspector":
            self.action_toggle_time_machine()
        elif cmd == "copy":
            self.action_copy_last()
        elif cmd == "save":
            name = args.strip() or "default"
            try:
                path = self._engine.save(name)
                self._notify(f"Session saved: {name}")
            except Exception as exc:
                self._notify(f"Save failed: {exc}")
        elif cmd == "load":
            name = args.strip() or "default"
            try:
                self._engine = ConversationEngine.load(
                    name, tools=self._engine.tools, hooks=self._engine.hooks,
                )
                self.model = self._engine.model
                self.title = f"Coding Agent — {self.model}"
                self.event_log.clear()
                self.query_one("#chat-panel", ChatPanel).clear()
                self._refresh_status()
                self._notify(f"Session loaded: {name} ({len(self._engine.messages)} messages)")
            except FileNotFoundError:
                self._notify(f"Session not found: {name}")
            except Exception as exc:
                self._notify(f"Load failed: {exc}")
        elif cmd == "sessions":
            self._session_db.migrate_from_jsonl()
            sessions = self._session_db.list_sessions(limit=15)
            if sessions:
                lines = []
                for s in sessions:
                    sid = s["id"][:12]
                    title = s.get("last_prompt") or s.get("title") or "(untitled)"
                    if len(title) > 50:
                        title = title[:47] + "..."
                    lines.append(f"  {sid}…  {title}")
                self._notify(f"Sessions ({len(sessions)}):\n" + "\n".join(lines))
            else:
                self._notify("No sessions found")
        elif cmd == "mode":
            if args:
                mode_str = args.strip().lower()
                modes = {m.value: m for m in PermissionMode}
                if mode_str in modes:
                    self.permission_mode = modes[mode_str]
                    self.permission_context.mode = self.permission_mode
                    self._notify(f"Permission mode: {self.permission_mode.value}")
                else:
                    self._notify(f"Unknown mode. Available: {', '.join(modes.keys())}")
            else:
                self._notify(f"Permission mode: {self.permission_mode.value}")
        elif cmd == "help":
            cmds = sorted([
                "/quit — exit", "/clear — clear chat", "/model [name] — show/set model",
                "/usage — token stats", "/reset — reset conversation",
                "/save [name] — save session", "/load [name] — load session",
                "/sessions — list sessions", "/mode [mode] — permission mode",
                "/help — this help", "/compact — compact context",
                "/cost — show cost estimate", "/version — show version",
                "/diff — show git diff", "/permissions — show permission mode",
                "/memory — show CLAUDE.md files", "/context — context stats",
                "/tasks — list tasks", "/fast — toggle fast mode",
                "/thinking — toggle thinking", "/vim — toggle vim indicator",
                "/export [path] — export conversation", "/branch — git branch",
                "/commit [msg] — git commit", "/review — git diff summary",
                "/status — session status", "/stats — detailed usage",
                "/files — list cwd files", "/env — environment info",
                "/doctor — run diagnostics", "/keybindings — show shortcuts",
                "/share — copy conversation", "/rewind — time machine",
                "/resume — resume last session",
                "/login — check API key", "/feedback — report issues",
            ])
            self._notify("\n".join(cmds))
        elif cmd == "version":
            from agent.cli import __version__
            self._notify(f"Coding Agent v{__version__}")
        elif cmd == "cost":
            e = self._engine
            # Rough cost estimate (Sonnet pricing)
            input_cost = e.total_input_tokens * 3.0 / 1_000_000
            output_cost = e.total_output_tokens * 15.0 / 1_000_000
            self._notify(
                f"Cost estimate: ${input_cost + output_cost:.4f} "
                f"(in: ${input_cost:.4f}, out: ${output_cost:.4f})"
            )
        elif cmd == "compact":
            self._notify("Compacting context...")
            self._engine.compact()
            self._refresh_status()
            # Show visual boundary in chat
            from agent.ui.messages import render_compact_boundary
            chat = self.query_one("#chat-panel", ChatPanel)
            chat.mount(Static(render_compact_boundary(), id=f"compact-{self._prompt_count}"))
            chat.scroll_end(animate=False)
            self._notify(f"Context compacted. Messages: {len(self._engine.messages)}")
        elif cmd == "diff":
            import subprocess
            try:
                result = subprocess.run(
                    ["git", "diff", "--stat"], capture_output=True, text=True, timeout=10
                )
                output = result.stdout.strip() or "(no changes)"
                self._notify(output)
            except Exception as exc:
                self._notify(f"git diff failed: {exc}")
        elif cmd == "permissions":
            self._notify(f"Permission mode: {self.permission_mode.value}")
        elif cmd == "memory":
            from agent.memory import find_claude_md_files
            files = find_claude_md_files()
            if files:
                self._notify(f"CLAUDE.md files:\n" + "\n".join(files))
            else:
                self._notify("No CLAUDE.md files found")
        elif cmd == "context":
            e = self._engine
            self._notify(
                f"Context: {len(e.messages)} messages, "
                f"~{e.total_input_tokens + e.total_output_tokens} tokens used"
            )
        elif cmd == "tasks":
            from agent.tasks import get_store
            store = get_store()
            tasks = store.list_all()
            if tasks:
                lines = [f"#{t.id} [{t.status}] {t.subject}" for t in tasks]
                self._notify("\n".join(lines))
            else:
                self._notify("No tasks")
        # ── Phase 3: New slash commands ──
        elif cmd == "fast":
            self.action_toggle_fast_mode()
        elif cmd == "thinking":
            self.action_toggle_thinking_mode()
        elif cmd == "theme":
            self._notify("Theme: terminal default (dark)")
        elif cmd == "vim":
            self._vim_mode = not getattr(self, "_vim_mode", False)
            try:
                self.query_one("#status-bar", StatusBar).set_vim_mode(self._vim_mode)
            except Exception:
                pass
            self._notify(f"Vim indicator: {'on' if self._vim_mode else 'off'}")
        elif cmd == "export":
            path = args.strip() or "conversation.md"
            try:
                self._export_conversation(path)
                self._notify(f"Exported to {path}")
            except Exception as exc:
                self._notify(f"Export failed: {exc}")
        elif cmd == "branch":
            import subprocess
            try:
                result = subprocess.run(
                    ["git", "branch", "--show-current"],
                    capture_output=True, text=True, timeout=5,
                )
                branch = result.stdout.strip() or "(detached)"
                self._notify(f"Branch: {branch}")
            except Exception as exc:
                self._notify(f"git branch failed: {exc}")
        elif cmd == "commit":
            import subprocess
            msg = args.strip() or "Update"
            try:
                result = subprocess.run(
                    ["git", "commit", "-m", msg],
                    capture_output=True, text=True, timeout=30,
                )
                output = result.stdout.strip() or result.stderr.strip()
                self._notify(output[:200])
            except Exception as exc:
                self._notify(f"git commit failed: {exc}")
        elif cmd == "review":
            import subprocess
            try:
                result = subprocess.run(
                    ["git", "diff", "--stat", "HEAD"],
                    capture_output=True, text=True, timeout=10,
                )
                output = result.stdout.strip() or "(no changes)"
                self._notify(output)
            except Exception as exc:
                self._notify(f"git diff failed: {exc}")
        elif cmd == "plan":
            self._notify("Plan mode: use /tasks to see current tasks")
        elif cmd == "effort":
            level = args.strip().lower() if args else ""
            if level in ("low", "med", "medium", "high"):
                self._notify(f"Effort set to: {level}")
            else:
                self._notify("Usage: /effort low|med|high")
        elif cmd == "add-dir":
            path = args.strip()
            if path and os.path.isdir(path):
                self._notify(f"Added directory: {os.path.abspath(path)}")
            else:
                self._notify(f"Directory not found: {path}" if path else "Usage: /add-dir <path>")
        elif cmd == "files":
            try:
                entries = sorted(os.listdir("."))[:30]
                self._notify("\n".join(entries))
            except Exception as exc:
                self._notify(f"Error: {exc}")
        elif cmd == "status":
            e = self._engine
            import subprocess
            branch = ""
            try:
                result = subprocess.run(
                    ["git", "branch", "--show-current"],
                    capture_output=True, text=True, timeout=5,
                )
                branch = result.stdout.strip()
            except Exception:
                pass
            self._notify(
                f"Model: {self.model}\n"
                f"Turn: {e.turn}/{self.max_turns}\n"
                f"Messages: {len(e.messages)}\n"
                f"Tokens: {e.total_input_tokens:,} in / {e.total_output_tokens:,} out\n"
                f"Mode: {self.permission_mode.value}\n"
                + (f"Branch: {branch}\n" if branch else "")
                + f"CWD: {os.getcwd()}"
            )
        elif cmd == "session":
            name = args.strip()
            if name:
                # Alias: /session name → /save name
                try:
                    self._engine.save(name)
                    self._notify(f"Session saved: {name}")
                except Exception as exc:
                    self._notify(f"Save failed: {exc}")
            else:
                names = ConversationEngine.list_sessions()
                if names:
                    self._notify(f"Sessions: {', '.join(names)}")
                else:
                    self._notify("No saved sessions")
        elif cmd == "rewind":
            self.action_toggle_time_machine()
        elif cmd == "tag":
            name = args.strip() or f"tag-{self._prompt_count}"
            self._notify(f"Tagged: {name} (turn {self._engine.turn})")
        elif cmd == "resume":
            # Migrate existing JSONL sessions on first use
            self._session_db.migrate_from_jsonl()
            sessions = self._session_db.list_sessions(limit=30)
            # Filter out current session
            sessions = [s for s in sessions if s["id"] != self._session_id]
            if not sessions:
                self._notify("No sessions to resume")
            elif args.strip():
                target = args.strip()
                match = self._session_db.resolve_session(target)
                if match and match["id"] != self._session_id:
                    self._resume_from_db(match["id"])
                else:
                    self._notify(f"No session matching: {target}")
            else:
                self._show_session_picker(sessions)
        elif cmd == "memory":
            contents = self._memory_store.get_contents()
            mem = contents["memory"]
            user = contents["user"]
            self._notify(f"MEMORY:\n{mem}\n\nUSER:\n{user}")
        elif cmd == "search":
            if not args.strip():
                self._notify("Usage: /search <query>")
            else:
                self._session_db.migrate_from_jsonl()
                results = self._session_db.search_sessions(args.strip())
                if not results:
                    self._notify(f"No sessions matching: {args.strip()}")
                else:
                    lines = [f"Found {len(results)} session(s):"]
                    for s in results[:10]:
                        title = s.get("last_prompt") or s.get("title") or s["id"][:12]
                        lines.append(f"  {s['id'][:12]}  {title}")
                    self._notify("\n".join(lines))
        elif cmd == "login":
            key = os.environ.get("ANTHROPIC_API_KEY", "")
            if key:
                masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "***"
                self._notify(f"API key: {masked}")
            else:
                self._notify("No ANTHROPIC_API_KEY set")
        elif cmd == "doctor":
            import shutil
            checks = []
            checks.append(f"Python: {os.sys.version.split()[0]}")
            checks.append(f"API key: {'set' if os.environ.get('ANTHROPIC_API_KEY') else 'NOT SET'}")
            checks.append(f"git: {'found' if shutil.which('git') else 'NOT FOUND'}")
            checks.append(f"CWD: {os.getcwd()}")
            checks.append(f"Model: {self.model}")
            self._notify("\n".join(checks))
        elif cmd == "keybindings":
            bindings = [
                "Ctrl+C — Interrupt/Quit", "Ctrl+D — Quit",
                "Ctrl+I — Time Machine", "Ctrl+Y — Copy last",
                "Ctrl+L — Redraw", "Ctrl+O — Toggle thinking",
                "Ctrl+R — History search", "Ctrl+G — External editor",
                "Ctrl+S — Stash input", "Ctrl+_ — Undo",
                "Meta+O — Fast mode", "Meta+T — Thinking mode",
                "Meta+P — Model picker", "Ctrl+Shift+P — Command palette",
                "Shift+Tab — Cycle permission mode",
                "Shift+Enter — Newline (multiline input)",
                "Escape — Cancel/Back",
            ]
            self._notify("\n".join(bindings))
        elif cmd == "share":
            text = self._export_as_markdown()
            _copy_to_clipboard(text)
            self._notify(f"Conversation copied ({len(text)} chars)")
        elif cmd == "stats":
            e = self._engine
            input_cost = e.total_input_tokens * 3.0 / 1_000_000
            output_cost = e.total_output_tokens * 15.0 / 1_000_000
            total = input_cost + output_cost
            self._notify(
                f"Turns: {e.turn}\n"
                f"Messages: {len(e.messages)}\n"
                f"Input tokens: {e.total_input_tokens:,}\n"
                f"Output tokens: {e.total_output_tokens:,}\n"
                f"Cost: ${total:.4f} (in: ${input_cost:.4f}, out: ${output_cost:.4f})"
            )
        elif cmd == "env":
            info = [
                f"CWD: {os.getcwd()}",
                f"HOME: {os.environ.get('HOME', '?')}",
                f"SHELL: {os.environ.get('SHELL', '?')}",
                f"EDITOR: {os.environ.get('EDITOR', 'vi')}",
                f"TERM: {os.environ.get('TERM', '?')}",
                f"API_KEY: {'set' if os.environ.get('ANTHROPIC_API_KEY') else 'NOT SET'}",
            ]
            self._notify("\n".join(info))
        elif cmd == "config":
            if args:
                self._notify(f"Config not yet implemented: {args}")
            else:
                self._notify("Usage: /config <key> [value]")
        elif cmd == "agents":
            self._notify("No sub-agents running")
        elif cmd == "feedback":
            self._notify("Report issues at: https://github.com/anthropics/claude-code/issues")
        elif cmd == "rename":
            title = args.strip()
            if title:
                self._session_db.update_session(self._session_id, title=title)
                self._notify(f"Session renamed: {title}")
            else:
                self._notify("Usage: /rename <title>")

    def _notify(self, msg: str) -> None:
        self.notify(msg, timeout=3)

    # ----- Modal result handlers -----

    def on_fuzzy_picker_selected(self, event) -> None:
        """Handle fuzzy picker selection — route by picker ID."""
        picker_id = event.picker_id
        # Remove the picker widget
        try:
            self.query_one(f"#{picker_id}").remove()
        except Exception:
            pass
        self.query_one("#input-area", InputArea).focus()

        if picker_id == "session-picker":
            self._resume_from_db(event.value)
        elif picker_id == "command-palette":
            self._on_slash_command(InputArea.SlashCommand(
                command=event.value.lstrip("/"), args="",
            ))
        else:
            # Model picker (default)
            self.model = event.value
            self._engine.model = self.model
            self.title = f"Coding Agent — {self.model}"
            self._refresh_status()
            self._notify(f"Model set to {event.label}")

    def on_fuzzy_picker_cancelled(self, event) -> None:
        try:
            self.query_one(f"#{event.picker_id}").remove()
        except Exception:
            pass
        self.query_one("#input-area", InputArea).focus()

    def on_history_search_selected(self, event) -> None:
        """Insert selected history item into input."""
        try:
            self.query_one("HistorySearch").remove()
        except Exception:
            pass
        input_area = self.query_one("#input-area", InputArea)
        input_area.focus()
        input_area.value = event.text

    def on_history_search_cancelled(self, event) -> None:
        try:
            self.query_one("HistorySearch").remove()
        except Exception:
            pass
        self.query_one("#input-area", InputArea).focus()

    # ----- Permission dialog handling -----

    @on(PermissionDialog.PermissionDecision)
    def _on_permission_decision(self, event: PermissionDialog.PermissionDecision) -> None:
        """Handle user's permission decision — relay to PermissionContext."""
        # Set the decision on the shared context (thread-safe, wakes the loop)
        self.permission_context.set_decision(event.tool_use_id, event.allowed)

        # Save rule if requested (persistent + session)
        if event.allowed and event.save_rule:
            # Add to session rules for immediate effect
            from agent.permissions import PermissionBehavior as PB, PermissionRule
            self.permission_context.session_allow_rules.append(
                PermissionRule(
                    tool_name=event.tool_name,
                    pattern=None,
                    behavior=PB.ALLOW,
                    source="session",
                )
            )
            # Also persist to settings
            save_rule_to_settings(
                event.tool_name,
                PermissionBehavior.ALLOW,
            )

        # Remove the dialog
        try:
            for dialog in self.query(PermissionDialog):
                dialog.remove()
        except Exception:
            pass

        # Restore focus to input
        try:
            self.query_one("#input-area", InputArea).focus()
        except Exception:
            pass

    def _show_permission_dialog(
        self, tool_use_id: str, tool_name: str, tool_input: dict, reason: str, path: str | None,
    ) -> None:
        """Show permission dialog on the main thread."""
        dialog = PermissionDialog(
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            tool_input=tool_input,
            reason=reason,
            path=path,
        )
        self.mount(dialog)
        dialog.focus()

    # ----- Agent worker -----

    @work(thread=True, exclusive=True, group="agent")
    def _run_agent(self, prompt: str) -> None:
        """Run the agent loop in a worker thread."""
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(self._agent_loop_async(prompt))
        finally:
            loop.close()

    async def _agent_loop_async(self, prompt: str) -> None:
        self._agent_running = True
        # Update UI to show running state
        self.call_from_thread(self._set_running, True)

        client = self.client or anthropic.AsyncAnthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        )

        try:
            async for event in self._engine.submit(prompt, client, permission_context=self.permission_context):
                # Handle permission requests — show dialog (loop waits via PermissionContext)
                if isinstance(event, PermissionRequest):
                    self.call_from_thread(
                        self._show_permission_dialog,
                        event.tool_use_id,
                        event.tool_name,
                        event.tool_input,
                        event.reason,
                        event.path,
                    )
                    continue

                # Append to shared event log with current snapshot
                self.event_log.append(event, self._engine.snapshot())
                # Record assistant text to DB
                self._record_event_to_db(event)
                # Schedule UI update on the main thread
                self.call_from_thread(self._on_new_event)
        except Exception as e:
            done = AgentDone(reason="error", final_text=str(e))
            self.event_log.append(done, self._engine.snapshot())
            self.call_from_thread(self._on_new_event)
        finally:
            self._agent_running = False
            # Flush accumulated text to DB
            self._flush_text_buf_to_db()
            # Update session DB with token counts
            self._session_db.update_session(
                self._session_id,
                input_tokens=self._engine.total_input_tokens,
                output_tokens=self._engine.total_output_tokens,
                message_count=len(self._engine.messages),
            )
            self.call_from_thread(self._set_running, False)

    def _set_running(self, active: bool) -> None:
        """Update UI running state on main thread."""
        try:
            self.query_one("#status-bar", StatusBar).set_running(active)
            self.query_one("#input-area", InputArea).set_running(active)
            # Ensure spinner is stopped when agent finishes
            if not active:
                self.query_one("#chat-panel", ChatPanel).set_streaming(False)
        except Exception:
            pass

    def _on_new_event(self) -> None:
        """Called on the main thread when a new event is appended."""
        if not self._time_machine_active:
            chat = self.query_one("#chat-panel", ChatPanel)
            # Update streaming state and spinner verb based on latest event
            from agent.events import ModelStart, TurnComplete, AgentDone, ToolCallStart, ToolResult
            records = self.event_log.all()
            if records:
                latest = records[-1].event
                if isinstance(latest, ModelStart):
                    chat.set_streaming(True)
                    chat.set_spinner_verb("thinking")
                elif isinstance(latest, ToolCallStart):
                    chat.set_spinner_verb(f"executing {latest.name}")
                    # Feed to tool progress panel
                    try:
                        self.query_one("#tool-progress", ToolProgressPanel).tool_started(
                            latest.tool_use_id, latest.name
                        )
                    except Exception:
                        pass
                elif isinstance(latest, ToolResult):
                    # Tool finished — stop spinner until next ModelStart
                    chat.set_streaming(False)
                    # Feed to tool progress panel
                    try:
                        self.query_one("#tool-progress", ToolProgressPanel).tool_completed(
                            latest.tool_use_id, latest.name, is_error=latest.is_error
                        )
                    except Exception:
                        pass
                elif isinstance(latest, (TurnComplete, AgentDone)):
                    chat.set_streaming(False)
            chat.append_new_events(records)
        self._refresh_status()

    # ----- Ctrl+C / Escape / Mode cycling -----

    def action_handle_ctrl_c(self) -> None:
        """Double-press Ctrl+C: first interrupts agent, second exits."""
        now = time.time()
        if self._agent_running:
            self._engine.interrupt()
            self._notify("Interrupted")
            self._last_ctrl_c = now
            return

        if now - self._last_ctrl_c < 2.0:
            self.exit()
        else:
            self._last_ctrl_c = now
            self._notify("Press Ctrl+C again to exit")

    def action_handle_escape(self) -> None:
        """Escape: cancel running agent or exit time machine."""
        if self._agent_running:
            self._engine.interrupt()
            self._notify("Cancelled")
        elif self._time_machine_active:
            self._exit_time_machine()

    def action_redraw_screen(self) -> None:
        """Ctrl+L: redraw screen."""
        self.refresh()

    def action_toggle_thinking(self) -> None:
        """Ctrl+O: toggle thinking block expand/collapse."""
        self._thinking_expanded = not self._thinking_expanded
        chat = self.query_one("#chat-panel", ChatPanel)
        chat.set_thinking_expanded(self._thinking_expanded)
        self._notify(f"Thinking: {'expanded' if self._thinking_expanded else 'collapsed'}")

    def action_cycle_mode(self) -> None:
        """Shift+Tab: cycle permission mode."""
        modes = list(PermissionMode)
        current_idx = modes.index(self.permission_mode)
        next_mode = modes[(current_idx + 1) % len(modes)]
        self.permission_mode = next_mode
        self.permission_context.mode = next_mode
        self._refresh_status()
        self._notify(f"Permission mode: {next_mode.value}")

    def action_toggle_fast_mode(self) -> None:
        """Meta+O: toggle fast mode."""
        self._fast_mode = not getattr(self, "_fast_mode", False)
        try:
            self.query_one("#status-bar", StatusBar).set_fast_mode(self._fast_mode)
        except Exception:
            pass
        self._notify(f"Fast mode: {'on' if self._fast_mode else 'off'}")

    def action_toggle_thinking_mode(self) -> None:
        """Meta+T: toggle extended thinking."""
        self._thinking_enabled = not getattr(self, "_thinking_enabled", True)
        # Update engine thinking budget
        if hasattr(self._engine, '_thinking_budget'):
            self._engine._thinking_budget = 10000 if self._thinking_enabled else 0
        try:
            self.query_one("#status-bar", StatusBar).set_thinking_enabled(self._thinking_enabled)
        except Exception:
            pass
        self._notify(f"Thinking: {'on' if self._thinking_enabled else 'off'}")

    def action_history_search(self) -> None:
        """Ctrl+R: open history search."""
        from agent.ui.history_search import HistorySearch
        # Remove existing if open
        try:
            existing = self.query_one("HistorySearch")
            existing.remove()
            return
        except Exception:
            pass
        picker = HistorySearch(id="history-search")
        self.mount(picker)
        picker.focus()

    def action_open_model_picker(self) -> None:
        """Meta+P: open model picker."""
        from agent.ui.model_picker import ModelPicker
        try:
            existing = self.query_one("ModelPicker")
            existing.remove()
            return
        except Exception:
            pass
        picker = ModelPicker(id="model-picker")
        self.mount(picker)
        picker.focus()

    def action_command_palette(self) -> None:
        """Ctrl+Shift+P: open command palette with all slash commands."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        try:
            existing = self.query_one("FuzzyPicker")
            existing.remove()
            return
        except Exception:
            pass
        commands = sorted(InputArea.SLASH_COMMANDS)
        items = [(f"/{cmd}", cmd) for cmd in commands]
        picker = FuzzyPicker(items=items, id="command-palette")
        self.mount(picker)
        picker.focus()

    def on_fuzzy_picker_selected_command(self, event) -> None:
        """Handle command palette selection — execute the slash command."""
        # Check if this came from the command palette
        try:
            sender_id = event.sender.id if event.sender else None
        except Exception:
            sender_id = None
        if sender_id == "command-palette":
            cmd = event.value
            try:
                event.sender.remove()
            except Exception:
                pass
            self.query_one("#input-area", InputArea).focus()
            # Dispatch as slash command
            self._on_slash_command(InputArea.SlashCommand(command=cmd, args=""))

    # ----- Time Machine -----

    def action_toggle_time_machine(self) -> None:
        if self._time_machine_active:
            self._exit_time_machine()
        else:
            self._enter_time_machine()

    def action_exit_time_machine(self) -> None:
        if self._time_machine_active:
            self._exit_time_machine()

    def _enter_time_machine(self) -> None:
        if len(self.event_log) == 0:
            self._notify("No events to inspect")
            return

        self._time_machine_active = True
        scrub = self.query_one("#scrub-bar", ScrubBar)
        scrub.set_range(len(self.event_log))
        scrub.snap_to_end()
        scrub.add_class("visible")
        scrub.focus()

        self.query_one("#input-area", InputArea).display = False
        self.query_one("#status-bar", StatusBar).set_time_machine(True)

        # Render at current position
        self._scrub_to(scrub.position)

    def _exit_time_machine(self) -> None:
        self._time_machine_active = False
        scrub = self.query_one("#scrub-bar", ScrubBar)
        scrub.remove_class("visible")

        input_area = self.query_one("#input-area", InputArea)
        input_area.display = True
        input_area.focus()

        status = self.query_one("#status-bar", StatusBar)
        status.set_time_machine(False)

        # Re-render all events (back to live)
        chat = self.query_one("#chat-panel", ChatPanel)
        chat.render_events(self.event_log.all())
        self._refresh_status()

    @on(ScrubBar.CursorMoved)
    def _on_scrub_cursor(self, event: ScrubBar.CursorMoved) -> None:
        self._scrub_to(event.position)

    def _scrub_to(self, position: int) -> None:
        """Re-render chat at event[0:position+1]."""
        records = self.event_log.slice(0, position + 1)
        chat = self.query_one("#chat-panel", ChatPanel)
        chat.render_events(records)

        # Update status from the snapshot at this position
        if records:
            snap = records[-1].state_snapshot
            self.query_one("#status-bar", StatusBar).update_from_snapshot(snap)

    # ----- Helpers -----

    def action_clear_chat(self) -> None:
        if self._time_machine_active:
            return
        self.event_log.clear()
        self.query_one("#chat-panel", ChatPanel).clear()
        self._refresh_status()

    def action_copy_last(self) -> None:
        """Copy the last assistant text response to clipboard."""
        text = self._get_last_text()
        if not text:
            self._notify("Nothing to copy")
            return
        _copy_to_clipboard(text)
        preview = text[:50] + "..." if len(text) > 50 else text
        self._notify(f"Copied: {preview}")

    def _get_last_text(self) -> str:
        """Extract the last assistant text from events."""
        from agent.events import TextDelta

        # Walk backwards to find the last contiguous run of TextDeltas
        records = self.event_log.all()
        text_parts: list[str] = []
        found = False
        for record in reversed(records):
            if isinstance(record.event, TextDelta):
                text_parts.append(record.event.text)
                found = True
            elif found:
                break
        text_parts.reverse()
        return "".join(text_parts)

    def _show_session_picker(self, sessions: list[dict]) -> None:
        """Show interactive session picker — matches Claude Code's LogSelector."""
        import time as _time
        from agent.ui.fuzzy_picker import FuzzyPicker

        # Remove existing picker if any
        try:
            self.query_one("#session-picker").remove()
        except Exception:
            pass

        def _relative_time(ts: float) -> str:
            diff = _time.time() - ts
            if diff < 60:
                return "just now"
            elif diff < 3600:
                return f"{int(diff / 60)}m ago"
            elif diff < 86400:
                return f"{int(diff / 3600)}h ago"
            else:
                return f"{int(diff / 86400)}d ago"

        # Store session data for lookup after selection
        self._resume_sessions = {s.get("id") or s.get("session_id", ""): s for s in sessions}

        items: list[tuple[str, str]] = []
        for s in sessions[:20]:  # Cap at 20
            sid = s.get("id") or s.get("session_id", "")
            # Primary: last user message (matches Claude Code's getLogDisplayTitle)
            display = s.get("last_prompt") or s.get("title") or s.get("first_prompt") or sid[:12]
            if len(display) > 50:
                display = display[:47] + "..."
            age = _relative_time(s.get("updated_at") or s.get("modified", 0))
            count = s.get("message_count", 0)
            # Show cwd basename for cross-directory context
            cwd = s.get("cwd", "")
            cwd_label = os.path.basename(cwd) if cwd else ""
            parts = []
            if cwd_label:
                parts.append(cwd_label)
            parts.append(age)
            if count:
                parts.append(f"{count} msgs")
            meta = " · ".join(parts)
            label = f"{display}  ·  {meta}"
            items.append((sid, label))

        picker = FuzzyPicker(items=items, title="Resume Session", id="session-picker")
        self.mount(picker)
        picker.focus()

    def _resume_from_db(self, session_id: str) -> None:
        """Resume a session from the SessionDB."""
        from rich.markdown import Markdown
        from agent.ui.messages import render_user_prompt

        try:
            data = self._session_db.resume_session(session_id)
            messages = data["messages"]
            if not messages:
                self._notify("Session has no messages to resume")
                return

            # Inject messages into engine
            self._engine.messages = messages
            self._engine.turn = len([m for m in messages if m.get("role") == "user"])
            if data.get("model"):
                self.model = data["model"]
                self._engine.model = self.model
            self.title = f"Coding Agent — {self.model}"

            # Clear UI
            self.event_log.clear()
            chat = self.query_one("#chat-panel", ChatPanel)
            chat.clear()

            # Display resumed messages in chat
            msg_id = 0
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", [])

                text = ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                    text = "\n".join(text_parts)

                if not text.strip():
                    continue

                if role == "user":
                    chat.mount(Static(
                        render_user_prompt(text),
                        id=f"resume-msg-{msg_id}",
                        classes="user-msg",
                    ))
                elif role == "assistant":
                    chat.mount(Static(
                        Markdown(text),
                        id=f"resume-msg-{msg_id}",
                        classes="msg-result",
                    ))
                msg_id += 1

            # Continue using this session ID
            self._session_id = session_id
            self._refresh_status()
            chat.scroll_end(animate=False)

            title = data.get("title", session_id[:12])
            self._notify(f"Resumed: {title} ({len(messages)} messages)")
        except Exception as exc:
            self._notify(f"Resume failed: {exc}")

    # ── DB message recording ──

    def _record_event_to_db(self, event: Any) -> None:
        """Record agent events to SessionDB (replaces transcript.append_event)."""
        import json as _json
        from agent.events import TextDelta, ToolCallStart, ToolResult

        if isinstance(event, TextDelta):
            self._text_buf.append(event.text)
            return  # Buffer text, flush later

        # Flush buffered text as assistant message
        self._flush_text_buf_to_db()

        if isinstance(event, ToolCallStart):
            content = _json.dumps([{
                "type": "tool_use", "id": event.tool_use_id,
                "name": event.name, "input": event.input,
            }])
            self._session_db.append_message(self._session_id, "assistant", content)
        elif isinstance(event, ToolResult):
            content = _json.dumps([{
                "type": "tool_result", "tool_use_id": event.tool_use_id,
                "content": event.output[:2000], "is_error": event.is_error,
            }])
            self._session_db.append_message(self._session_id, "user", content)

    def _flush_text_buf_to_db(self) -> None:
        """Flush accumulated TextDelta chunks as one assistant message."""
        if self._text_buf:
            import json as _json
            text = "".join(self._text_buf)
            self._text_buf = []
            content = _json.dumps([{"type": "text", "text": text}])
            self._session_db.append_message(self._session_id, "assistant", content)

    def _export_as_markdown(self) -> str:
        """Export conversation as markdown text."""
        from agent.events import TextDelta, ToolCallStart, ToolResult, AgentDone
        lines = []
        text_buf = []
        for record in self.event_log.all():
            ev = record.event
            if isinstance(ev, TextDelta):
                text_buf.append(ev.text)
            else:
                if text_buf:
                    lines.append("".join(text_buf))
                    text_buf = []
                if isinstance(ev, ToolCallStart):
                    lines.append(f"\n**Tool: {ev.name}**")
                    if ev.name == "bash":
                        cmd = ev.input.get("command", "")
                        lines.append(f"```\n{cmd}\n```")
                elif isinstance(ev, ToolResult):
                    if ev.is_error:
                        lines.append(f"*Error:* {ev.output[:200]}")
                    else:
                        lines.append(f"*Result:* {len(ev.output)} chars")
                elif isinstance(ev, AgentDone):
                    lines.append(f"\n---\n*{ev.reason}*")
        if text_buf:
            lines.append("".join(text_buf))
        return "\n".join(lines)

    def _export_conversation(self, path: str) -> None:
        """Export conversation to a markdown file."""
        text = self._export_as_markdown()
        with open(path, "w") as f:
            f.write(text)

    def _refresh_status(self) -> None:
        snap = self.event_log.latest_snapshot
        self.query_one("#status-bar", StatusBar).update_from_snapshot(snap)

        # Lua UI status hook
        if self.hooks and self.hooks.available:
            custom = self.hooks.on_ui_status(self._engine.snapshot())
            if custom:
                self.query_one("#status-bar", StatusBar).set_custom_status(custom)
