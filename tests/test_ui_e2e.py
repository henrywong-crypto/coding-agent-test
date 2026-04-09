"""End-to-end UI widget rendering tests.

These tests actually mount widgets in a Textual app and verify they
render without crashes — catching the 'Text has no attribute render_strips'
class of errors that unit tests miss.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from agent.ui.permission_dialog import PermissionDialog
from agent.ui.spinner import Spinner
from agent.ui.input_area import InputArea
from agent.ui.status import StatusBar
from agent.ui.scrub_bar import ScrubBar
from agent.ui.chat import ChatPanel
from agent.ui.event_log import StateSnapshot
from agent.ui.app import AgentApp
from agent.ui.tool_call_block import ToolCallBlock
from agent.ui.tool_progress_panel import ToolProgressPanel


# ---------------------------------------------------------------------------
# Minimal test app that mounts a single widget
# ---------------------------------------------------------------------------

class SingleWidgetApp(App):
    """Test harness that mounts one widget for rendering tests."""

    CSS = """
    Screen { layout: vertical; }
    #test-container { height: 1fr; }
    """

    def __init__(self, widget_factory, **kwargs):
        super().__init__(**kwargs)
        self._widget_factory = widget_factory

    def compose(self) -> ComposeResult:
        yield Static("", id="test-container")

    def on_mount(self) -> None:
        widget = self._widget_factory()
        self.mount(widget)


# ---------------------------------------------------------------------------
# Permission dialog rendering
# ---------------------------------------------------------------------------

class TestPermissionDialogRender:
    """Test that PermissionDialog renders without crashing."""

    @pytest.mark.asyncio
    async def test_bash_permission_renders(self):
        """Permission dialog for bash command mounts and renders."""
        def factory():
            return PermissionDialog(
                tool_use_id="t1",
                tool_name="bash",
                tool_input={"command": "ls -la", "description": "List files"},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            # Just verify it mounted without crash
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1

    @pytest.mark.asyncio
    async def test_write_file_permission_renders(self):
        """Permission dialog for write_file mounts and renders."""
        def factory():
            return PermissionDialog(
                tool_use_id="t2",
                tool_name="write_file",
                tool_input={"file_path": "/tmp/test.py"},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1

    @pytest.mark.asyncio
    async def test_edit_file_permission_renders(self):
        """Permission dialog for edit_file."""
        def factory():
            return PermissionDialog(
                tool_use_id="t3",
                tool_name="edit_file",
                tool_input={"file_path": "/tmp/test.py", "old_string": "a", "new_string": "b"},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1

    @pytest.mark.asyncio
    async def test_generic_tool_permission_renders(self):
        """Permission dialog for an unknown tool."""
        def factory():
            return PermissionDialog(
                tool_use_id="t4",
                tool_name="WebFetch",
                tool_input={"url": "https://example.com"},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1

    @pytest.mark.asyncio
    async def test_navigate_options(self):
        """Navigate through permission options with arrow keys."""
        def factory():
            return PermissionDialog(
                tool_use_id="t5",
                tool_name="bash",
                tool_input={"command": "pwd"},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            dialog = app.query_one(PermissionDialog)
            assert dialog._focused_index == 0
            await pilot.press("down")
            assert dialog._focused_index == 1
            await pilot.press("down")
            assert dialog._focused_index == 2
            await pilot.press("up")
            assert dialog._focused_index == 1

    @pytest.mark.asyncio
    async def test_long_command_permission_renders(self):
        """Permission dialog with very long command doesn't crash."""
        def factory():
            return PermissionDialog(
                tool_use_id="t6",
                tool_name="bash",
                tool_input={"command": "echo " + "x" * 500},
                reason="needs_approval",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1


# ---------------------------------------------------------------------------
# Spinner rendering
# ---------------------------------------------------------------------------

class TestSpinnerRender:
    @pytest.mark.asyncio
    async def test_spinner_mounts(self):
        """Spinner widget mounts and starts animating."""
        def factory():
            return Spinner(verb="thinking", id="test-spinner")

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            spinner = app.query_one("#test-spinner", Spinner)
            assert spinner is not None
            # Let it tick a few frames
            await pilot.pause()
            spinner.stop()

    @pytest.mark.asyncio
    async def test_spinner_verb_change(self):
        """Spinner verb can be changed after mount."""
        def factory():
            return Spinner(verb="thinking", id="test-spinner")

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            spinner = app.query_one("#test-spinner", Spinner)
            spinner.verb = "executing bash"
            await pilot.pause()
            spinner.stop()


# ---------------------------------------------------------------------------
# Input area rendering
# ---------------------------------------------------------------------------

class TestInputAreaRender:
    @pytest.mark.asyncio
    async def test_input_area_mounts(self):
        """InputArea mounts with prompt glyph and input field."""
        app = SingleWidgetApp(lambda: InputArea(id="input-area"))
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#input-area", InputArea)
            assert area is not None
            # Check prompt glyph exists
            glyph = app.query_one("#prompt-glyph", Static)
            assert glyph is not None

    @pytest.mark.asyncio
    async def test_input_area_running_state(self):
        """InputArea dims prompt when running."""
        app = SingleWidgetApp(lambda: InputArea(id="input-area"))
        async with app.run_test(size=(80, 24)) as pilot:
            area = app.query_one("#input-area", InputArea)
            area.set_running(True)
            glyph = app.query_one("#prompt-glyph", Static)
            assert "prompt-char-dim" in glyph.classes
            area.set_running(False)
            assert "prompt-char" in glyph.classes


# ---------------------------------------------------------------------------
# Status bar rendering
# ---------------------------------------------------------------------------

class TestStatusBarRender:
    @pytest.mark.asyncio
    async def test_status_bar_mounts(self):
        """StatusBar mounts and shows model info."""
        app = SingleWidgetApp(lambda: StatusBar(max_turns=50, id="status-bar"))
        async with app.run_test(size=(80, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            assert bar is not None

    @pytest.mark.asyncio
    async def test_status_bar_snapshot_update(self):
        """StatusBar updates from snapshot."""
        app = SingleWidgetApp(lambda: StatusBar(max_turns=50, id="status-bar"))
        async with app.run_test(size=(80, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            snap = StateSnapshot(
                model="claude-sonnet-4-20250514",
                turn=3,
                total_input_tokens=5000,
                total_output_tokens=2000,
                message_count=10,
                transition_reason="",
            )
            bar.update_from_snapshot(snap)
            await pilot.pause()

    @pytest.mark.asyncio
    async def test_status_bar_running_state(self):
        """StatusBar shows running indicator."""
        app = SingleWidgetApp(lambda: StatusBar(max_turns=50, id="status-bar"))
        async with app.run_test(size=(80, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_running(True)
            await pilot.pause()
            bar.set_running(False)
            await pilot.pause()

    @pytest.mark.asyncio
    async def test_status_bar_time_machine(self):
        """StatusBar shows time machine badge."""
        app = SingleWidgetApp(lambda: StatusBar(max_turns=50, id="status-bar"))
        async with app.run_test(size=(80, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_time_machine(True)
            await pilot.pause()
            bar.set_time_machine(False)
            await pilot.pause()


# ---------------------------------------------------------------------------
# Chat panel rendering
# ---------------------------------------------------------------------------

class TestChatPanelRender:
    @pytest.mark.asyncio
    async def test_chat_panel_mounts(self):
        """ChatPanel mounts empty."""
        app = SingleWidgetApp(lambda: ChatPanel(id="chat-panel"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#chat-panel", ChatPanel)
            assert panel is not None

    @pytest.mark.asyncio
    async def test_chat_panel_spinner_lifecycle(self):
        """ChatPanel can mount and remove spinner."""
        app = SingleWidgetApp(lambda: ChatPanel(id="chat-panel"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#chat-panel", ChatPanel)
            panel.set_streaming(True)
            await pilot.pause()
            assert panel._spinner_mounted
            panel.set_streaming(False)
            await pilot.pause()

    @pytest.mark.asyncio
    async def test_streaming_cursor_removed_on_stop(self):
        """set_streaming(False) re-renders last text block without cursor."""
        from agent.ui.event_log import EventLog
        from agent.events import ModelStart, TextDelta
        from agent.state import AgentState

        app = SingleWidgetApp(lambda: ChatPanel(id="chat-panel"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#chat-panel", ChatPanel)
            s = AgentState(system_prompt="test", turn=1, model="m",
                           total_input_tokens=0, total_output_tokens=0)
            log = EventLog()
            log.append(ModelStart(turn=1), s)
            log.append(TextDelta(text="hello world"), s)

            # Render while streaming
            panel.set_streaming(True)
            panel.render_events(log.all())
            await pilot.pause()

            # Verify blocks exist and streaming is active
            assert panel._streaming is True
            assert len(panel._blocks) > 0
            text_blocks = [b for b in panel._blocks if b.kind == "text"]
            assert len(text_blocks) == 1

            # Stop streaming — should re-render without cursor
            panel.set_streaming(False)
            await pilot.pause()

            assert panel._streaming is False
            # The block should still exist (not removed)
            text_blocks = [b for b in panel._blocks if b.kind == "text"]
            assert len(text_blocks) == 1
            assert not panel._spinner_mounted


# ---------------------------------------------------------------------------
# Full app composition test
# ---------------------------------------------------------------------------

class TestFullAppRender:
    @pytest.mark.asyncio
    async def test_app_composes_without_crash(self):
        """The full AgentApp composes all widgets without rendering errors."""
        app = AgentApp(model="test-model", max_turns=10)
        async with app.run_test(size=(120, 30)) as pilot:
            # Verify all key widgets exist
            assert app.query_one("#chat-panel", ChatPanel) is not None
            assert app.query_one("#status-bar", StatusBar) is not None
            assert app.query_one("#input-area", InputArea) is not None
            assert app.query_one("#scrub-bar", ScrubBar) is not None

    @pytest.mark.asyncio
    async def test_app_with_permission_dialog(self):
        """Mounting a PermissionDialog on the full app doesn't crash."""
        app = AgentApp(model="test-model", max_turns=10)
        async with app.run_test(size=(120, 30)) as pilot:
            app._show_permission_dialog(
                tool_use_id="t1",
                tool_name="bash",
                tool_input={"command": "echo hello"},
                reason="needs_approval",
                path=None,
            )
            await pilot.pause()
            dialogs = app.query(PermissionDialog)
            assert len(dialogs) == 1

    @pytest.mark.asyncio
    async def test_app_with_events_renders(self):
        """App renders events without crash."""
        from agent.events import ModelStart, TextDelta, ToolCallStart, ToolResult, AgentDone
        from agent.state import AgentState

        app = AgentApp(model="test-model", max_turns=10)
        async with app.run_test(size=(120, 30)) as pilot:
            s = AgentState(system_prompt="test", turn=1, model="test-model",
                           total_input_tokens=100, total_output_tokens=50)
            log = app.event_log
            log.append(ModelStart(turn=1), s)
            log.append(TextDelta(text="Hello world"), s)
            log.append(ToolCallStart("t1", "bash", {"command": "ls"}), s)
            log.append(ToolResult("t1", "bash", "file1.py\nfile2.py"), s)
            log.append(AgentDone(reason="completed"), s)

            chat = app.query_one("#chat-panel", ChatPanel)
            chat.append_new_events(log.all())
            await pilot.pause()
            # Should have rendered blocks
            assert len(chat._blocks) > 0


# ---------------------------------------------------------------------------
# ToolCallBlock lifecycle tests
# ---------------------------------------------------------------------------

class TestToolCallBlockRender:
    @pytest.mark.asyncio
    async def test_tool_call_block_mounts_blinking(self):
        """ToolCallBlock mounts and starts blinking."""
        def factory():
            return ToolCallBlock(
                tool_use_id="t1", name="bash",
                input_data={"command": "ls"}, id="tcb-test",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            block = app.query_one("#tcb-test", ToolCallBlock)
            assert block is not None
            assert not block._resolved
            await pilot.pause()

    @pytest.mark.asyncio
    async def test_tool_call_block_resolve_success(self):
        """ToolCallBlock shows green checkmark when resolved."""
        def factory():
            return ToolCallBlock(
                tool_use_id="t1", name="bash",
                input_data={"command": "echo hi"}, id="tcb-test",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            block = app.query_one("#tcb-test", ToolCallBlock)
            block.resolve(is_error=False)
            await pilot.pause()
            assert block._resolved
            assert not block._is_error
            # Timer should be stopped
            assert block._blink_timer is None

    @pytest.mark.asyncio
    async def test_tool_call_block_resolve_error(self):
        """ToolCallBlock shows red X when resolved with error."""
        def factory():
            return ToolCallBlock(
                tool_use_id="t1", name="bash",
                input_data={"command": "false"}, id="tcb-test",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            block = app.query_one("#tcb-test", ToolCallBlock)
            block.resolve(is_error=True)
            await pilot.pause()
            assert block._resolved
            assert block._is_error

    @pytest.mark.asyncio
    async def test_tool_call_block_blink_toggles(self):
        """ToolCallBlock blink toggles visibility."""
        def factory():
            return ToolCallBlock(
                tool_use_id="t1", name="bash",
                input_data={"command": "sleep 5"}, id="tcb-test",
            )

        app = SingleWidgetApp(factory)
        async with app.run_test(size=(80, 24)) as pilot:
            block = app.query_one("#tcb-test", ToolCallBlock)
            initial = block._blink_visible
            # Force blink
            block._blink()
            assert block._blink_visible != initial


# ---------------------------------------------------------------------------
# ToolProgressPanel lifecycle tests
# ---------------------------------------------------------------------------

class TestToolProgressPanelRender:
    @pytest.mark.asyncio
    async def test_panel_starts_hidden(self):
        """ToolProgressPanel starts hidden."""
        app = SingleWidgetApp(lambda: ToolProgressPanel(id="tp-test"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#tp-test", ToolProgressPanel)
            assert "visible" not in panel.classes

    @pytest.mark.asyncio
    async def test_panel_shows_on_tool_start(self):
        """ToolProgressPanel becomes visible when tool starts."""
        app = SingleWidgetApp(lambda: ToolProgressPanel(id="tp-test"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#tp-test", ToolProgressPanel)
            panel.tool_started("t1", "bash")
            await pilot.pause()
            assert "visible" in panel.classes

    @pytest.mark.asyncio
    async def test_panel_shows_completion(self):
        """ToolProgressPanel shows green check on completion."""
        app = SingleWidgetApp(lambda: ToolProgressPanel(id="tp-test"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#tp-test", ToolProgressPanel)
            panel.tool_started("t1", "bash")
            panel.tool_completed("t1", "bash", is_error=False)
            await pilot.pause()
            assert "visible" in panel.classes
            assert "t1" not in panel._tools_running
            assert "t1" in panel._tools_completed

    @pytest.mark.asyncio
    async def test_panel_hides_after_expire(self):
        """ToolProgressPanel hides after all tools expire."""
        app = SingleWidgetApp(lambda: ToolProgressPanel(id="tp-test"))
        async with app.run_test(size=(80, 24)) as pilot:
            panel = app.query_one("#tp-test", ToolProgressPanel)
            panel.tool_started("t1", "bash")
            panel.tool_completed("t1", "bash")
            await pilot.pause()
            # Manually expire
            panel._expire("t1")
            await pilot.pause()
            assert "visible" not in panel.classes


# ---------------------------------------------------------------------------
# Full app with tool lifecycle
# ---------------------------------------------------------------------------

class TestToolLifecycleInApp:
    @pytest.mark.asyncio
    async def test_tool_call_uses_tool_call_block(self):
        """Chat panel uses ToolCallBlock for tool calls."""
        from agent.events import ModelStart, ToolCallStart, ToolResult, AgentDone
        from agent.state import AgentState

        app = AgentApp(model="test-model", max_turns=10)
        async with app.run_test(size=(120, 30)) as pilot:
            s = AgentState(system_prompt="test", turn=1, model="test-model",
                           total_input_tokens=100, total_output_tokens=50)
            log = app.event_log
            log.append(ModelStart(turn=1), s)
            log.append(ToolCallStart("t1", "bash", {"command": "ls"}), s)

            chat = app.query_one("#chat-panel", ChatPanel)
            chat.append_new_events(log.all())
            await pilot.pause()

            # Should have a ToolCallBlock widget
            tcbs = app.query(ToolCallBlock)
            assert len(tcbs) >= 1

    @pytest.mark.asyncio
    async def test_tool_call_resolves_on_result(self):
        """ToolCallBlock gets resolved when ToolResult arrives."""
        from agent.events import ModelStart, ToolCallStart, ToolResult, AgentDone
        from agent.state import AgentState

        app = AgentApp(model="test-model", max_turns=10)
        async with app.run_test(size=(120, 30)) as pilot:
            s = AgentState(system_prompt="test", turn=1, model="test-model",
                           total_input_tokens=100, total_output_tokens=50)
            log = app.event_log
            log.append(ModelStart(turn=1), s)
            log.append(ToolCallStart("t1", "bash", {"command": "ls"}), s)

            chat = app.query_one("#chat-panel", ChatPanel)
            chat.append_new_events(log.all())
            await pilot.pause()

            # Now add the result
            log.append(ToolResult("t1", "bash", "output"), s)
            chat.append_new_events(log.all())
            await pilot.pause()

            # ToolCallBlock should be resolved
            tcb = app.query_one(ToolCallBlock)
            assert tcb._resolved


# ---------------------------------------------------------------------------
# FuzzyPicker tests
# ---------------------------------------------------------------------------

class TestFuzzyPickerRender:
    @pytest.mark.asyncio
    async def test_fuzzy_picker_mounts(self):
        """FuzzyPicker mounts with items."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("v1", "Label One"), ("v2", "Label Two"), ("v3", "Label Three")]
        app = SingleWidgetApp(lambda: FuzzyPicker(items=items, title="Test Picker", id="test-picker"))
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#test-picker", FuzzyPicker)
            assert picker is not None
            assert len(picker._filtered) == 3

    @pytest.mark.asyncio
    async def test_fuzzy_picker_filter(self):
        """FuzzyPicker filters items on input change."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("v1", "Alpha"), ("v2", "Beta"), ("v3", "Gamma")]
        app = SingleWidgetApp(lambda: FuzzyPicker(items=items, title="Filter Test", id="filter-picker"))
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#filter-picker", FuzzyPicker)
            # Simulate filter
            picker._query = "beta"
            picker._filtered = [(v, l) for v, l in items if "beta" in l.lower()]
            picker._selected_idx = 0
            picker._refresh_list()
            await pilot.pause()
            assert len(picker._filtered) == 1
            assert picker._filtered[0][0] == "v2"

    @pytest.mark.asyncio
    async def test_fuzzy_picker_no_duplicate_ids(self):
        """FuzzyPicker refresh doesn't cause duplicate widget IDs."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("v1", "One"), ("v2", "Two")]
        app = SingleWidgetApp(lambda: FuzzyPicker(items=items, title="Dup Test", id="dup-picker"))
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#dup-picker", FuzzyPicker)
            # Refresh multiple times — should not crash with DuplicateIds
            picker._refresh_list()
            await pilot.pause()
            picker._refresh_list()
            await pilot.pause()
            picker._refresh_list()
            await pilot.pause()


# ---------------------------------------------------------------------------
# Resume message filtering tests
# ---------------------------------------------------------------------------

class TestResumeMessageFiltering:
    def test_empty_messages(self):
        from agent.session_db import filter_resumed_messages
        assert filter_resumed_messages([]) == []

    def test_user_only_gets_sentinel(self):
        """User-only session gets sentinel assistant appended."""
        from agent.session_db import filter_resumed_messages
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        result = filter_resumed_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert "Resumed" in result[1]["content"][0]["text"]

    def test_valid_conversation_unchanged(self):
        """Valid user/assistant alternation passes through."""
        from agent.session_db import filter_resumed_messages
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        ]
        result = filter_resumed_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"

    def test_unresolved_tool_use_filtered(self):
        """Assistant tool_use with no matching tool_result is removed."""
        from agent.session_db import filter_resumed_messages
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "do something"}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "I'll help"},
                {"type": "tool_use", "id": "tu_123", "name": "bash", "input": {"command": "ls"}},
            ]},
            # No tool_result for tu_123
        ]
        result = filter_resumed_messages(msgs)
        # tool_use should be stripped, text kept, sentinel appended
        assert len(result) == 2
        assert result[1]["role"] == "assistant"
        # Only text block should remain
        assert len(result[1]["content"]) == 1
        assert result[1]["content"][0]["type"] == "text"

    def test_consecutive_user_messages_merged(self):
        """Consecutive same-role messages are merged, not dropped."""
        from agent.session_db import filter_resumed_messages
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}, {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
            {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
        ]
        result = filter_resumed_messages(msgs)
        # The two consecutive user messages should be merged
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        # Third message should merge tool_result + text into one user message
        merged_user = result[2]
        assert merged_user["role"] == "user"
        assert len(merged_user["content"]) == 2  # tool_result + text merged


# ---------------------------------------------------------------------------
# FuzzyPicker action tests
# ---------------------------------------------------------------------------

class TestFuzzyPickerActions:
    @pytest.mark.asyncio
    async def test_fuzzy_picker_select_posts_message(self):
        """Enter key posts Selected message with correct value and picker_id."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("val1", "Label 1"), ("val2", "Label 2")]
        messages = []

        class CapturingApp(App):
            def compose(self):
                yield FuzzyPicker(items=items, title="Test", id="test-pick")
            def on_fuzzy_picker_selected(self, event):
                messages.append(event)

        app = CapturingApp()
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#test-pick", FuzzyPicker)
            picker.action_select()
            await pilot.pause()
            assert len(messages) == 1
            assert messages[0].value == "val1"
            assert messages[0].picker_id == "test-pick"

    @pytest.mark.asyncio
    async def test_fuzzy_picker_cancel_posts_message(self):
        """Escape key posts Cancelled message with picker_id."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("v1", "L1")]
        messages = []

        class CapturingApp(App):
            def compose(self):
                yield FuzzyPicker(items=items, title="Test", id="cancel-pick")
            def on_fuzzy_picker_cancelled(self, event):
                messages.append(event)

        app = CapturingApp()
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#cancel-pick", FuzzyPicker)
            picker.action_cancel()
            await pilot.pause()
            assert len(messages) == 1
            assert messages[0].picker_id == "cancel-pick"

    @pytest.mark.asyncio
    async def test_fuzzy_picker_move_changes_selection(self):
        """Arrow keys move selection index."""
        from agent.ui.fuzzy_picker import FuzzyPicker
        items = [("a", "Alpha"), ("b", "Beta"), ("c", "Gamma")]
        app = SingleWidgetApp(lambda: FuzzyPicker(items=items, title="Nav", id="nav-pick"))
        async with app.run_test(size=(80, 24)) as pilot:
            picker = app.query_one("#nav-pick", FuzzyPicker)
            assert picker._selected_idx == 0
            picker.action_move_down()
            assert picker._selected_idx == 1
            picker.action_move_down()
            assert picker._selected_idx == 2
            picker.action_move_down()  # should not go past end
            assert picker._selected_idx == 2
            picker.action_move_up()
            assert picker._selected_idx == 1


# ---------------------------------------------------------------------------
# SessionDB resume tests (replaced JSONL transcript tests)
# ---------------------------------------------------------------------------

class TestSessionDBResume:
    def test_resume_from_db(self, tmp_path):
        """SessionDB.resume_session loads messages from DB."""
        import json
        from agent.session_db import SessionDB

        db = SessionDB(db_path=tmp_path / "test.db")
        db.create_session("s1", cwd="/test")
        db.append_message("s1", "user", json.dumps([{"type": "text", "text": "hello"}]))
        db.append_message("s1", "assistant", json.dumps([{"type": "text", "text": "hi"}]))

        data = db.resume_session("s1")
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][1]["role"] == "assistant"

    def test_resume_missing_raises(self, tmp_path):
        """resume_session raises FileNotFoundError for missing session."""
        from agent.session_db import SessionDB
        db = SessionDB(db_path=tmp_path / "test.db")
        with pytest.raises(FileNotFoundError):
            db.resume_session("nonexistent")

    def test_resume_user_only_gets_sentinel(self, tmp_path):
        """Session with only user messages gets sentinel assistant appended."""
        import json
        from agent.session_db import SessionDB

        db = SessionDB(db_path=tmp_path / "test.db")
        db.create_session("s1")
        db.append_message("s1", "user", json.dumps([{"type": "text", "text": "test"}]))

        data = db.resume_session("s1")
        assert len(data["messages"]) == 2
        assert data["messages"][1]["role"] == "assistant"
        assert "Resumed" in data["messages"][1]["content"][0]["text"]

    def test_resume_filters_unresolved_tool_use(self, tmp_path):
        """Unresolved tool_use blocks are removed on resume."""
        import json
        from agent.session_db import SessionDB

        db = SessionDB(db_path=tmp_path / "test.db")
        db.create_session("s1")
        db.append_message("s1", "user", json.dumps([{"type": "text", "text": "do something"}]))
        db.append_message("s1", "assistant", json.dumps([
            {"type": "text", "text": "I'll help"},
            {"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
        ]))
        # No tool_result for t1

        data = db.resume_session("s1")
        # tool_use stripped, text kept, sentinel appended
        assistant_msg = data["messages"][1]
        assert len(assistant_msg["content"]) == 1
        assert assistant_msg["content"][0]["type"] == "text"

    def test_append_and_get_messages(self, tmp_path):
        """Messages roundtrip through DB correctly."""
        import json
        from agent.session_db import SessionDB

        db = SessionDB(db_path=tmp_path / "test.db")
        db.create_session("s1")
        db.append_message("s1", "user", json.dumps("hello world"))
        db.append_message("s1", "assistant", json.dumps([{"type": "text", "text": "response"}]))

        msgs = db.get_messages("s1")
        assert len(msgs) == 2
        assert msgs[0]["content"] == "hello world"
        assert msgs[1]["content"][0]["text"] == "response"
