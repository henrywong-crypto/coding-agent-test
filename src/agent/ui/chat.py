"""ChatPanel — immutable block-based rendering.

Each merged block (text, thinking, tool call, etc.) is a separate Static
widget with a stable ID. Updates only touch the widgets that changed —
never clear-and-rewrite the whole panel.

Tool calls use ToolCallBlock (blinking indicator while running, green/red
when resolved). Tool results auto-collapse after 30 seconds.

The same component is used in both live mode and time machine mode.
"""

from __future__ import annotations

import time

from rich.markdown import Markdown
from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Static

from agent.events import (
    AgentDone,
    ErrorRecovery,
    ModelStart,
    TextDelta,
    ThinkingDelta,
    ToolCallStart,
    ToolProgress,
    ToolResult,
    TurnComplete,
)
from agent.ui.event_log import EventRecord
from agent.ui.messages import (
    render_done,
    render_error_recovery,
    render_thinking,
    render_tool_call,
    render_tool_progress,
    render_tool_result,
    render_tool_result_collapsed,
    render_turn_separator,
)

RESULT_COLLAPSE_TTL = 30  # seconds before tool results auto-collapse


# ---------------------------------------------------------------------------
# Merge consecutive TextDelta / ThinkingDelta events into single blocks
# ---------------------------------------------------------------------------

class MergedBlock:
    """A merged block with a stable identity."""

    __slots__ = ("kind", "data", "block_id")

    def __init__(self, kind: str, data: str | object, block_id: int) -> None:
        self.kind = kind        # "text" | "thinking" | "event"
        self.data = data        # str for text/thinking, Event for event
        self.block_id = block_id  # monotonic, used as widget id

    def __eq__(self, other):
        if not isinstance(other, MergedBlock):
            return NotImplemented
        return (self.kind == other.kind
                and self.data == other.data
                and self.block_id == other.block_id)


def merge_events(records: list[EventRecord]) -> list[MergedBlock]:
    """Merge consecutive TextDeltas and ThinkingDeltas into blocks.

    Each block gets a stable block_id that increments only when a new
    block starts — so appending more TextDeltas keeps the same block_id.
    """
    blocks: list[MergedBlock] = []
    text_buf: list[str] = []
    thinking_buf: list[str] = []
    next_id = 0

    def flush_text():
        nonlocal text_buf, next_id
        if text_buf:
            blocks.append(MergedBlock("text", "".join(text_buf), next_id))
            text_buf = []
            next_id += 1

    def flush_thinking():
        nonlocal thinking_buf, next_id
        if thinking_buf:
            blocks.append(MergedBlock("thinking", "".join(thinking_buf), next_id))
            thinking_buf = []
            next_id += 1

    for record in records:
        event = record.event
        if isinstance(event, TextDelta):
            flush_thinking()
            text_buf.append(event.text)
        elif isinstance(event, ThinkingDelta):
            flush_text()
            thinking_buf.append(event.text)
        else:
            flush_text()
            flush_thinking()
            blocks.append(MergedBlock("event", event, next_id))
            next_id += 1

    flush_text()
    flush_thinking()
    return blocks


def _fix_unclosed_fences(content: str) -> str:
    """Close unclosed code fences so Markdown parser doesn't show raw ```."""
    fence_count = content.count("```")
    if fence_count % 2 == 1:
        # Odd number of fences — unclosed code block, close it
        content = content + "\n```"
    return content


def _block_to_renderable(block: MergedBlock, *, streaming: bool = False, thinking_expanded: bool = False) -> Markdown | Text | None:
    """Convert a MergedBlock to a Rich renderable."""
    if block.kind == "text":
        content = block.data
        if streaming:
            content = content + "\u258c"  # ▌ cursor during streaming
        # Fix unclosed code fences (common during streaming)
        content = _fix_unclosed_fences(content)
        try:
            return Markdown(content)
        except Exception:
            return Text(content)
    elif block.kind == "thinking":
        return render_thinking(block.data, collapsed=not thinking_expanded)
    elif block.kind == "event":
        return _event_to_renderable(block.data)
    return None


def _block_css_class(block: MergedBlock) -> str:
    """Return CSS class(es) for a block based on its type."""
    if block.kind == "event":
        event = block.data
        if isinstance(event, ModelStart):
            return "turn-start"
        elif isinstance(event, ToolResult):
            return "msg-result"
        elif isinstance(event, AgentDone):
            return "msg-done"
    return ""


# ---------------------------------------------------------------------------
# ChatPanel — container of immutable Static widgets, diff-updated
# ---------------------------------------------------------------------------

def _widget_id(block_id: int) -> str:
    return f"blk-{block_id}"


class ChatPanel(VerticalScroll):
    """Renders agent events as individually-replaceable Static widgets.

    Each merged block gets its own Static with a stable ID.
    Tool calls get a ToolCallBlock (blinking lifecycle).
    Only widgets that actually changed are updated — the rest are untouched.
    Works the same for live mode and time machine mode.
    """

    DEFAULT_CSS = """
    ChatPanel {
        scrollbar-size: 1 1;
        padding: 0 1;
    }
    ChatPanel > Static {
        height: auto;
        margin: 0;
        padding: 0;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._blocks: list[MergedBlock] = []
        self._streaming: bool = False
        self._spinner_mounted: bool = False
        self._thinking_expanded: bool = False
        # Track resolved tool IDs and auto-collapse state
        self._resolved_tools: dict[str, bool] = {}  # tool_use_id → is_error
        self._result_timestamps: dict[int, float] = {}  # block_id → completion time
        self._collapsed_results: set[int] = set()  # block_ids already collapsed

    def set_streaming(self, active: bool) -> None:
        """Set streaming state — shows cursor on last text block."""
        was_streaming = self._streaming
        self._streaming = active
        if active and not self._spinner_mounted:
            self._mount_spinner()
        elif not active:
            if self._spinner_mounted:
                self._remove_spinner()
            # Re-render last text block to remove the ▌ cursor
            if was_streaming and self._blocks:
                for block in reversed(self._blocks):
                    if block.kind == "text":
                        wid = _widget_id(block.block_id)
                        renderable = _block_to_renderable(block, streaming=False, thinking_expanded=self._thinking_expanded)
                        if renderable:
                            try:
                                self.query_one(f"#{wid}", Static).update(renderable)
                            except Exception:
                                pass
                        break

    def set_spinner_verb(self, verb: str) -> None:
        """Update spinner verb text (e.g., 'thinking', 'executing bash')."""
        try:
            spinner = self.query_one("#chat-spinner")
            spinner.verb = verb  # type: ignore
        except Exception:
            pass

    def _mount_spinner(self) -> None:
        from agent.ui.spinner import Spinner
        try:
            spinner = Spinner(verb="thinking", id="chat-spinner")
            self.mount(spinner)
            self._spinner_mounted = True
        except Exception:
            pass

    def _remove_spinner(self) -> None:
        try:
            spinner = self.query_one("#chat-spinner")
            spinner.stop()  # type: ignore
            spinner.remove()
            self._spinner_mounted = False
        except Exception:
            self._spinner_mounted = False

    def set_thinking_expanded(self, expanded: bool) -> None:
        """Toggle thinking block expansion and re-render."""
        self._thinking_expanded = expanded
        for block in self._blocks:
            if block.kind == "thinking":
                widget_id = f"block-{block.block_id}"
                try:
                    widget = self.query_one(f"#{widget_id}", Static)
                    widget.update(_block_to_renderable(block, thinking_expanded=expanded))
                except Exception:
                    pass

    @property
    def _is_near_bottom(self) -> bool:
        """True if the user hasn't scrolled up to read history."""
        if self.max_scroll_y == 0:
            return True
        return self.scroll_y >= self.max_scroll_y - 3

    def _build_resolved_map(self, blocks: list[MergedBlock]) -> dict[str, bool]:
        """Build map of tool_use_id → is_error from ToolResult events."""
        resolved = {}
        for block in blocks:
            if block.kind == "event" and isinstance(block.data, ToolResult):
                resolved[block.data.tool_use_id] = block.data.is_error
        return resolved

    def _sync_blocks(self, new_blocks: list[MergedBlock]) -> None:
        """Diff old blocks vs new blocks, updating only what changed.

        - Same block_id + same data → skip (widget already correct)
        - Same block_id + different data → update widget content in-place
        - New block_id → mount new widget
        - Old block_id not in new set → remove widget

        Tool calls use ToolCallBlock with blinking lifecycle.
        Tool results schedule auto-collapse after RESULT_COLLAPSE_TTL.
        """
        from agent.ui.tool_call_block import ToolCallBlock

        old_ids = {b.block_id for b in self._blocks}
        new_ids = {b.block_id for b in new_blocks}
        old_data = {b.block_id: b.data for b in self._blocks}

        # Build resolved tool map
        new_resolved = self._build_resolved_map(new_blocks)

        # Remove widgets for blocks that no longer exist
        for removed_id in old_ids - new_ids:
            wid = _widget_id(removed_id)
            try:
                self.query_one(f"#{wid}").remove()
            except Exception:
                pass

        # Find the last text block for streaming cursor
        last_text_id = None
        if self._streaming:
            for b in reversed(new_blocks):
                if b.kind == "text":
                    last_text_id = b.block_id
                    break

        # Update existing or mount new
        for block in new_blocks:
            wid = _widget_id(block.block_id)
            is_streaming_block = (block.block_id == last_text_id)

            # ToolCallStart → use ToolCallBlock with blinking lifecycle
            if block.kind == "event" and isinstance(block.data, ToolCallStart):
                event = block.data
                if block.block_id in old_ids:
                    # Existing: check if newly resolved
                    if event.tool_use_id in new_resolved and event.tool_use_id not in self._resolved_tools:
                        try:
                            widget = self.query_one(f"#{wid}", ToolCallBlock)
                            widget.resolve(is_error=new_resolved[event.tool_use_id])
                        except Exception:
                            pass
                else:
                    # New: mount ToolCallBlock
                    tcb = ToolCallBlock(
                        tool_use_id=event.tool_use_id,
                        name=event.name,
                        input_data=event.input,
                        id=wid,
                    )
                    self.mount(tcb)
                    # If already resolved (e.g., time machine replay), resolve immediately
                    if event.tool_use_id in new_resolved:
                        # Will be resolved after mount via call_later
                        self.call_later(lambda w=tcb, err=new_resolved[event.tool_use_id]: w.resolve(is_error=err))
                continue

            # ToolResult → track for auto-collapse
            if block.kind == "event" and isinstance(block.data, ToolResult):
                if block.block_id not in self._result_timestamps:
                    self._result_timestamps[block.block_id] = time.time()
                    # Schedule auto-collapse
                    bid = block.block_id
                    result_event = block.data
                    if not result_event.is_error:
                        self.set_timer(RESULT_COLLAPSE_TTL, lambda b=bid, e=result_event: self._collapse_result(b, e))

            # Default rendering for all other blocks
            renderable = _block_to_renderable(block, streaming=is_streaming_block, thinking_expanded=self._thinking_expanded)
            if renderable is None:
                continue

            if block.block_id in old_ids:
                if old_data.get(block.block_id) != block.data or is_streaming_block:
                    try:
                        self.query_one(f"#{wid}", Static).update(renderable)
                    except Exception:
                        pass
            else:
                css_class = _block_css_class(block)
                self.mount(Static(renderable, id=wid, classes=css_class))

        # Update resolved map
        self._resolved_tools = new_resolved
        self._blocks = list(new_blocks)

    def _collapse_result(self, block_id: int, event: ToolResult) -> None:
        """Auto-collapse a tool result to a 1-line summary."""
        if block_id in self._collapsed_results:
            return
        self._collapsed_results.add(block_id)
        wid = _widget_id(block_id)
        try:
            widget = self.query_one(f"#{wid}", Static)
            widget.update(render_tool_result_collapsed(event.name, len(event.output)))
        except Exception:
            pass

    def render_events(self, records: list[EventRecord]) -> None:
        """Render from a list of event records.

        Diffs against current state — only touches changed widgets.
        """
        was_at_bottom = self._is_near_bottom
        new_blocks = merge_events(records)
        self._sync_blocks(new_blocks)
        if was_at_bottom:
            self.scroll_end(animate=False)

    def append_new_events(self, records: list[EventRecord]) -> None:
        """Incremental update for live mode. Same diff logic."""
        was_at_bottom = self._is_near_bottom
        new_blocks = merge_events(records)
        self._sync_blocks(new_blocks)
        if was_at_bottom:
            self.scroll_end(animate=False)

    def clear(self) -> None:
        """Remove all blocks."""
        self._blocks.clear()
        self._resolved_tools.clear()
        self._result_timestamps.clear()
        self._collapsed_results.clear()
        self.remove_children()


# ---------------------------------------------------------------------------
# Event → renderable (for non-text/non-thinking events)
# ---------------------------------------------------------------------------

def _event_to_renderable(event) -> Text | None:
    """Convert a non-text event to a Rich Text, or None to skip."""
    if isinstance(event, ToolCallStart):
        # Fallback — normally handled by ToolCallBlock in _sync_blocks
        return render_tool_call(event.name, event.input)
    elif isinstance(event, ToolResult):
        return render_tool_result(
            event.name,
            event.output,
            is_error=event.is_error,
            was_truncated=event.was_truncated,
        )
    elif isinstance(event, ToolProgress):
        return render_tool_progress(event.data)
    elif isinstance(event, TurnComplete):
        return render_turn_separator(event.turn)
    elif isinstance(event, ErrorRecovery):
        return render_error_recovery(event.error_type, event.attempt, event.action)
    elif isinstance(event, AgentDone):
        return render_done(event.reason, event.final_text)
    elif isinstance(event, ModelStart):
        return Text("")  # Spacer — CSS class turn-start gives it height: 1
    return None
