"""End-to-end UI flow tests using Textual Pilot.

These tests simulate realistic agent interaction flows by injecting
events directly into the EventLog and verifying the UI state —
widget rendering, mode switching, scrubbing, and slash commands.

No real API calls are made.
"""

from __future__ import annotations

import pytest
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
from agent.state import AgentState
from agent.ui.app import AgentApp
from agent.ui.chat import ChatPanel, MergedBlock, _widget_id
from agent.ui.input_area import InputArea
from agent.ui.messages import INDICATOR
from agent.ui.scrub_bar import ScrubBar
from agent.ui.status import StatusBar


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _inject_conversation(app: AgentApp) -> AgentState:
    """Inject a realistic multi-turn conversation into the app's event log.

    Flow: user asks → model thinks → model responds → tool call → tool result
          → model responds again → done.
    Returns the final state for assertions.
    """
    s1 = AgentState(system_prompt="test", turn=1, model="test-model",
                    total_input_tokens=1000, total_output_tokens=500)
    s2 = AgentState(system_prompt="test", turn=2, model="test-model",
                    total_input_tokens=3000, total_output_tokens=1500)

    log = app.event_log
    # Turn 1: thinking + text + tool
    log.append(ModelStart(turn=1), s1)
    log.append(ThinkingDelta(text="Let me check "), s1)
    log.append(ThinkingDelta(text="the code."), s1)
    log.append(TextDelta(text="I'll read "), s1)
    log.append(TextDelta(text="the file."), s1)
    log.append(ToolCallStart("t1", "read_file", {"path": "src/main.py"}), s1)
    log.append(ToolResult("t1", "read_file", "def main(): pass"), s1)
    log.append(TurnComplete(turn=1, has_tool_calls=True), s1)

    # Turn 2: final response
    log.append(ModelStart(turn=2), s2)
    log.append(TextDelta(text="The file contains "), s2)
    log.append(TextDelta(text="a main function."), s2)
    log.append(AgentDone(reason="completed"), s2)

    return s2


def _inject_error_flow(app: AgentApp) -> None:
    """Inject a flow with errors and recovery."""
    s = AgentState(system_prompt="test", turn=1, model="test-model")

    log = app.event_log
    log.append(ModelStart(turn=1), s)
    log.append(TextDelta(text="Let me try..."), s)
    log.append(ToolCallStart("t1", "bash", {"command": "rm -rf /"}), s)
    log.append(ToolResult("t1", "bash", "Permission denied", is_error=True), s)
    log.append(ErrorRecovery("api_error", 1, "retry"), s)
    log.append(TextDelta(text="Let me fix that."), s)
    log.append(AgentDone(reason="completed"), s)


def _inject_long_conversation(app: AgentApp, n_turns: int = 5) -> None:
    """Inject a conversation with many turns for scrubbing tests."""
    for turn in range(1, n_turns + 1):
        s = AgentState(system_prompt="test", turn=turn, model="test-model",
                       total_input_tokens=turn * 1000,
                       total_output_tokens=turn * 500)
        app.event_log.append(ModelStart(turn=turn), s)
        app.event_log.append(TextDelta(text=f"Response for turn {turn}. "), s)
        app.event_log.append(TextDelta(text=f"More details here."), s)
        if turn < n_turns:
            app.event_log.append(ToolCallStart(f"t{turn}", "bash", {"command": f"echo {turn}"}), s)
            app.event_log.append(ToolResult(f"t{turn}", "bash", str(turn)), s)
            app.event_log.append(TurnComplete(turn=turn, has_tool_calls=True), s)
    app.event_log.append(AgentDone(reason="completed"), s)


@pytest.fixture
def app():
    return AgentApp(system_prompt="test", model="test-model", max_turns=10)


# ---------------------------------------------------------------------------
# Flow 1: Full conversation renders correctly
# ---------------------------------------------------------------------------

class TestConversationFlow:
    """Simulate a full multi-turn conversation and verify rendering."""

    @pytest.mark.asyncio
    async def test_blocks_rendered_for_conversation(self, app):
        """All event types produce correct number of blocks."""
        async with app.run_test() as pilot:
            _inject_conversation(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            blocks = chat._blocks

            # Expected blocks:
            # 0: ModelStart (event)
            # 1: thinking "Let me check the code." (merged)
            # 2: text "I'll read the file." (merged)
            # 3: ToolCallStart (event)
            # 4: ToolResult (event)
            # 5: TurnComplete (event)
            # 6: ModelStart (event)
            # 7: text "The file contains a main function." (merged)
            # 8: AgentDone (event)
            kinds = [b.kind for b in blocks]
            assert kinds.count("text") == 2  # two text blocks
            assert kinds.count("thinking") == 1
            assert kinds.count("event") >= 4  # ModelStart, ToolCall, ToolResult, Done, etc.

    @pytest.mark.asyncio
    async def test_text_blocks_are_merged(self, app):
        """Consecutive TextDeltas produce a single merged text block."""
        async with app.run_test() as pilot:
            _inject_conversation(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            text_blocks = [b for b in chat._blocks if b.kind == "text"]
            assert text_blocks[0].data == "I'll read the file."
            assert text_blocks[1].data == "The file contains a main function."

    @pytest.mark.asyncio
    async def test_thinking_block_is_merged(self, app):
        """Consecutive ThinkingDeltas produce a single thinking block."""
        async with app.run_test() as pilot:
            _inject_conversation(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            thinking = [b for b in chat._blocks if b.kind == "thinking"]
            assert len(thinking) == 1
            assert thinking[0].data == "Let me check the code."

    @pytest.mark.asyncio
    async def test_status_bar_reflects_final_state(self, app):
        """Status bar shows state from the latest event."""
        async with app.run_test() as pilot:
            final_state = _inject_conversation(app)
            app._refresh_status()
            await pilot.pause()

            status = app.query_one("#status-bar", StatusBar)
            assert status._snapshot.turn == 2
            assert status._snapshot.total_input_tokens == 3000

    @pytest.mark.asyncio
    async def test_widgets_have_unique_ids(self, app):
        """Each block widget has a unique DOM id."""
        async with app.run_test() as pilot:
            _inject_conversation(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            statics = chat.query(Static)
            ids = [s.id for s in statics if s.id]
            assert len(ids) == len(set(ids))  # all unique


# ---------------------------------------------------------------------------
# Flow 2: Error recovery renders correctly
# ---------------------------------------------------------------------------

class TestErrorFlow:
    @pytest.mark.asyncio
    async def test_error_result_creates_block(self, app):
        """Tool error and error recovery both render as blocks."""
        async with app.run_test() as pilot:
            _inject_error_flow(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            event_blocks = [b for b in chat._blocks if b.kind == "event"]

            # Should have: ModelStart, ToolCallStart, ToolResult(error),
            #              ErrorRecovery, AgentDone
            event_types = [type(b.data).__name__ for b in event_blocks]
            assert "ToolResult" in event_types
            assert "ErrorRecovery" in event_types

    @pytest.mark.asyncio
    async def test_text_around_error_is_separate(self, app):
        """Text before and after error are separate merged blocks."""
        async with app.run_test() as pilot:
            _inject_error_flow(app)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            texts = [b for b in chat._blocks if b.kind == "text"]
            assert len(texts) == 2
            assert texts[0].data == "Let me try..."
            assert texts[1].data == "Let me fix that."


# ---------------------------------------------------------------------------
# Flow 3: Time machine scrubbing through a conversation
# ---------------------------------------------------------------------------

class TestTimeMachineFlow:
    @pytest.mark.asyncio
    async def test_enter_and_scrub_back(self, app):
        """Enter time machine and scrub to an earlier point."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=3)

            await pilot.press("ctrl+i")
            assert app._time_machine_active

            scrub = app.query_one("#scrub-bar", ScrubBar)
            total = scrub.total
            assert total == len(app.event_log)

            # Scrub to halfway
            mid = total // 2
            scrub.set_position(mid)
            await pilot.pause()

            # Chat should show fewer blocks than full conversation
            chat = app.query_one("#chat-panel", ChatPanel)
            mid_blocks = len(chat._blocks)

            # Now scrub to end
            scrub.set_position(total - 1)
            await pilot.pause()
            end_blocks = len(chat._blocks)

            assert mid_blocks <= end_blocks

    @pytest.mark.asyncio
    async def test_scrub_to_start_shows_minimal(self, app):
        """Scrubbing to position 0 shows only the first event."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=3)

            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)
            scrub.set_position(0)
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            # Position 0 = first event only (ModelStart, which is a non-rendered event)
            # So blocks may be 0 or 1
            assert len(chat._blocks) <= 1

    @pytest.mark.asyncio
    async def test_status_bar_shows_snapshot_at_cursor(self, app):
        """Status bar reflects the state at the scrub cursor, not current."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=5)

            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)

            # Scrub to event index 3 (should be in turn 1 still)
            scrub.set_position(3)
            await pilot.pause()

            status = app.query_one("#status-bar", StatusBar)
            assert status._snapshot.turn <= 2  # early in conversation

    @pytest.mark.asyncio
    async def test_escape_restores_full_view(self, app):
        """Escaping time machine restores all blocks."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=3)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            full_blocks = len(chat._blocks)

            # Enter time machine and scrub back
            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)
            scrub.set_position(2)
            await pilot.pause()

            partial_blocks = len(chat._blocks)
            assert partial_blocks < full_blocks

            # Escape back to live
            await pilot.press("escape")
            await pilot.pause()

            assert not app._time_machine_active
            assert len(chat._blocks) == full_blocks

    @pytest.mark.asyncio
    async def test_scrub_position_navigation(self, app):
        """Scrub position can be moved programmatically."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=3)

            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)
            end_pos = scrub.position

            # Move back
            scrub.set_position(end_pos - 1)
            await pilot.pause()
            assert scrub.position == end_pos - 1

            # Move forward
            scrub.set_position(end_pos)
            await pilot.pause()
            assert scrub.position == end_pos

    @pytest.mark.asyncio
    async def test_scrub_jump_to_start_and_end(self, app):
        """Scrub can jump to start and end of timeline."""
        async with app.run_test() as pilot:
            _inject_long_conversation(app, n_turns=3)

            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)

            scrub.set_position(0)
            await pilot.pause()
            assert scrub.position == 0

            scrub.set_position(scrub.total - 1)
            await pilot.pause()
            assert scrub.position == scrub.total - 1


# ---------------------------------------------------------------------------
# Flow 4: Slash commands in sequence
# ---------------------------------------------------------------------------

class TestSlashCommandFlow:
    @pytest.mark.asyncio
    async def test_model_switch_then_reset(self, app):
        """Switch model, verify, then reset clears everything."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)

            # Switch model
            input_area.value = "/model new-model"
            await pilot.press("enter")
            await pilot.pause()
            assert app.model == "new-model"
            assert "new-model" in app.title

            # Inject some events
            s = AgentState(system_prompt="test", turn=1, model="new-model")
            app.event_log.append(TextDelta(text="hello"), s)
            app._on_new_event()
            await pilot.pause()
            assert len(app.event_log) == 1

            # Reset
            input_area.value = "/reset"
            await pilot.press("enter")
            await pilot.pause()
            assert len(app.event_log) == 0
            assert app._engine.turn == 0

    @pytest.mark.asyncio
    async def test_clear_then_new_events(self, app):
        """Clear chat, then new events render fresh."""
        async with app.run_test() as pilot:
            s = AgentState(system_prompt="test", turn=1)
            app.event_log.append(TextDelta(text="old message"), s)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            assert len(chat._blocks) == 1

            # Clear
            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/clear"
            await pilot.press("enter")
            await pilot.pause()
            assert len(chat._blocks) == 0

            # New events
            app.event_log.append(TextDelta(text="new message"), s)
            app._on_new_event()
            await pilot.pause()
            assert len(chat._blocks) == 1
            assert chat._blocks[0].data == "new message"

    @pytest.mark.asyncio
    async def test_inspector_toggle_via_command(self, app):
        """Toggle inspector on and off via /inspector command."""
        async with app.run_test() as pilot:
            s = AgentState(system_prompt="test")
            app.event_log.append(TextDelta(text="x"), s)

            input_area = app.query_one("#input-area", InputArea)

            # Enter
            input_area.value = "/inspector"
            await pilot.press("enter")
            await pilot.pause()
            assert app._time_machine_active

            # Exit via escape
            await pilot.press("escape")
            await pilot.pause()
            assert not app._time_machine_active


# ---------------------------------------------------------------------------
# Flow 5: Incremental diff updates (immutability)
# ---------------------------------------------------------------------------

class TestImmutableRendering:
    @pytest.mark.asyncio
    async def test_growing_text_updates_in_place(self, app):
        """New TextDeltas update existing block, don't create new one."""
        async with app.run_test() as pilot:
            s = AgentState(system_prompt="test", turn=1)
            chat = app.query_one("#chat-panel", ChatPanel)

            # First delta
            app.event_log.append(TextDelta(text="Hello "), s)
            app._on_new_event()
            await pilot.pause()

            assert len(chat._blocks) == 1
            assert chat._blocks[0].data == "Hello "
            first_block_id = chat._blocks[0].block_id

            # Second delta — same block should update
            app.event_log.append(TextDelta(text="world!"), s)
            app._on_new_event()
            await pilot.pause()

            assert len(chat._blocks) == 1
            assert chat._blocks[0].data == "Hello world!"
            assert chat._blocks[0].block_id == first_block_id  # same ID

    @pytest.mark.asyncio
    async def test_new_event_type_creates_new_block(self, app):
        """A non-text event after text creates a separate block."""
        async with app.run_test() as pilot:
            s = AgentState(system_prompt="test", turn=1)
            chat = app.query_one("#chat-panel", ChatPanel)

            app.event_log.append(TextDelta(text="text"), s)
            app.event_log.append(ToolCallStart("t1", "bash", {"cmd": "ls"}), s)
            app._on_new_event()
            await pilot.pause()

            assert len(chat._blocks) == 2
            assert chat._blocks[0].kind == "text"
            assert chat._blocks[1].kind == "event"

    @pytest.mark.asyncio
    async def test_completed_blocks_not_recreated(self, app):
        """Adding new events doesn't recreate old finalized blocks."""
        async with app.run_test() as pilot:
            s = AgentState(system_prompt="test", turn=1)
            chat = app.query_one("#chat-panel", ChatPanel)

            # Create a finalized block sequence
            app.event_log.append(TextDelta(text="first"), s)
            app.event_log.append(ToolCallStart("t1", "bash", {}), s)
            app._on_new_event()
            await pilot.pause()

            old_ids = [b.block_id for b in chat._blocks]

            # Add more events
            app.event_log.append(ToolResult("t1", "bash", "ok"), s)
            app.event_log.append(TextDelta(text="second"), s)
            app._on_new_event()
            await pilot.pause()

            # Old block IDs should still be present
            new_ids = [b.block_id for b in chat._blocks]
            for old_id in old_ids:
                assert old_id in new_ids


# ---------------------------------------------------------------------------
# Flow 6: Multiple prompts without collisions
# ---------------------------------------------------------------------------

class TestMultiplePrompts:
    @pytest.mark.asyncio
    async def test_two_prompts_no_id_collision(self, app):
        """Submitting two prompts doesn't crash on duplicate widget IDs."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)

            # First prompt
            input_area.value = "first question"
            await pilot.press("enter")
            await pilot.pause()

            # Second prompt — should not crash
            input_area.value = "second question"
            await pilot.press("enter")
            await pilot.pause()

            # Both user-prompt widgets should exist
            chat = app.query_one("#chat-panel", ChatPanel)
            user_prompts = [
                w for w in chat.query(Static)
                if w.id and w.id.startswith("user-prompt-")
            ]
            assert len(user_prompts) == 2

    @pytest.mark.asyncio
    async def test_prompt_counter_increments(self, app):
        """Each prompt gets a unique incrementing counter."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)

            for i in range(3):
                input_area.value = f"prompt {i}"
                await pilot.press("enter")
                await pilot.pause()

            assert app._prompt_count == 3


# ---------------------------------------------------------------------------
# Flow 7: Input history navigation
# ---------------------------------------------------------------------------

class TestInputHistory:
    @pytest.mark.asyncio
    async def test_up_arrow_recalls_last(self, app):
        """Up arrow recalls the last submitted prompt."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)

            input_area.value = "first"
            await pilot.press("enter")
            await pilot.pause()

            input_area.value = "second"
            await pilot.press("enter")
            await pilot.pause()

            assert input_area.value == ""

            # Up should recall "second"
            await pilot.press("up")
            await pilot.pause()
            assert input_area.value == "second"

            # Up again should recall "first"
            await pilot.press("up")
            await pilot.pause()
            assert input_area.value == "first"

    @pytest.mark.asyncio
    async def test_down_arrow_moves_forward(self, app):
        """Down arrow after Up moves forward through history."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)

            input_area.value = "aaa"
            await pilot.press("enter")
            input_area.value = "bbb"
            await pilot.press("enter")
            await pilot.pause()

            # Go back twice
            await pilot.press("up")
            await pilot.press("up")
            await pilot.pause()
            assert input_area.value == "aaa"

            # Go forward
            await pilot.press("down")
            await pilot.pause()
            assert input_area.value == "bbb"

            # Go forward past end clears
            await pilot.press("down")
            await pilot.pause()
            assert input_area.value == ""
