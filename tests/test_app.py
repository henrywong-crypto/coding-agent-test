"""Integration tests for AgentApp using Textual Pilot."""

from __future__ import annotations

import pytest

from agent.events import AgentDone, ModelStart, TextDelta, ToolCallStart, ToolResult, TurnComplete
from agent.state import AgentState
from agent.ui.app import AgentApp
from agent.ui.chat import ChatPanel
from agent.ui.event_log import EventLog
from agent.ui.input_area import InputArea
from agent.ui.scrub_bar import ScrubBar
from agent.ui.status import StatusBar


@pytest.fixture
def app():
    """Create an AgentApp with no real client (for UI testing only)."""
    return AgentApp(system_prompt="test", model="test-model", max_turns=10)


class TestAppMount:
    @pytest.mark.asyncio
    async def test_app_mounts(self, app):
        async with app.run_test() as pilot:
            assert app.query_one("#chat-panel", ChatPanel)
            assert app.query_one("#status-bar", StatusBar)
            assert app.query_one("#input-area", InputArea)
            assert app.query_one("#scrub-bar", ScrubBar)

    @pytest.mark.asyncio
    async def test_title_shows_model(self, app):
        async with app.run_test() as pilot:
            assert "test-model" in app.title

    @pytest.mark.asyncio
    async def test_input_area_has_focus(self, app):
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)
            assert input_area.has_focus


class TestTimeMachine:
    @pytest.mark.asyncio
    async def test_no_events_shows_notify(self, app):
        """Toggle time machine with no events shows notification."""
        async with app.run_test() as pilot:
            await pilot.press("ctrl+i")
            # Should not enter time machine with 0 events
            assert not app._time_machine_active

    @pytest.mark.asyncio
    async def test_enter_time_machine_with_events(self, app):
        """Can enter time machine when events exist."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test", turn=1, model="test-model")
            app.event_log.append(ModelStart(turn=1), state)
            app.event_log.append(TextDelta(text="hello"), state)
            app.event_log.append(AgentDone(reason="completed"), state)

            await pilot.press("ctrl+i")
            assert app._time_machine_active

            scrub = app.query_one("#scrub-bar", ScrubBar)
            assert scrub.has_class("visible")

    @pytest.mark.asyncio
    async def test_escape_exits_time_machine(self, app):
        """Escape returns to live mode."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test", turn=1)
            app.event_log.append(TextDelta(text="hello"), state)

            await pilot.press("ctrl+i")
            assert app._time_machine_active

            await pilot.press("escape")
            assert not app._time_machine_active

            input_area = app.query_one("#input-area", InputArea)
            assert input_area.display is True

    @pytest.mark.asyncio
    async def test_scrub_bar_shows_event_count(self, app):
        """Scrub bar shows correct total."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test")
            for i in range(5):
                app.event_log.append(TextDelta(text=f"t{i}"), state)

            await pilot.press("ctrl+i")
            scrub = app.query_one("#scrub-bar", ScrubBar)
            assert scrub.total == 5


class TestSlashCommands:
    @pytest.mark.asyncio
    async def test_clear_command(self, app):
        """The /clear command clears the event log."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test")
            app.event_log.append(TextDelta(text="hello"), state)
            app._on_new_event()  # Simulate update

            assert len(app.event_log) == 1

            # Type /clear
            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/clear"
            await pilot.press("enter")
            await pilot.pause()

            assert len(app.event_log) == 0

    @pytest.mark.asyncio
    async def test_model_command_set(self, app):
        """/model name changes the model."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/model claude-opus-4-20250514"
            await pilot.press("enter")
            await pilot.pause()

            assert app.model == "claude-opus-4-20250514"
            assert "claude-opus-4-20250514" in app.title

    @pytest.mark.asyncio
    async def test_model_command_query(self, app):
        """/model without args shows current model."""
        async with app.run_test() as pilot:
            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/model"
            await pilot.press("enter")
            await pilot.pause()
            # Should not crash, just notify

    @pytest.mark.asyncio
    async def test_reset_command(self, app):
        """/reset clears state and events."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test")
            app.event_log.append(TextDelta(text="hello"), state)

            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/reset"
            await pilot.press("enter")
            await pilot.pause()

            assert len(app.event_log) == 0
            assert app._engine.turn == 0

    @pytest.mark.asyncio
    async def test_inspector_command(self, app):
        """/inspector toggles time machine."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test")
            app.event_log.append(TextDelta(text="hello"), state)

            input_area = app.query_one("#input-area", InputArea)
            input_area.value = "/inspector"
            await pilot.press("enter")
            await pilot.pause()

            assert app._time_machine_active


class TestStatusBar:
    @pytest.mark.asyncio
    async def test_status_exists(self, app):
        async with app.run_test() as pilot:
            status = app.query_one("#status-bar", StatusBar)
            assert status is not None

    @pytest.mark.asyncio
    async def test_status_updates_from_events(self, app):
        async with app.run_test() as pilot:
            state = AgentState(
                system_prompt="test",
                turn=3,
                model="claude-sonnet-4-20250514",
                total_input_tokens=5000,
                total_output_tokens=1000,
            )
            app.event_log.append(TextDelta(text="x"), state)
            app._refresh_status()
            await pilot.pause()

            status = app.query_one("#status-bar", StatusBar)
            assert status._snapshot.turn == 3


class TestEventLogIntegration:
    @pytest.mark.asyncio
    async def test_event_log_shared(self, app):
        """App's event log is accessible and append-only."""
        async with app.run_test() as pilot:
            assert len(app.event_log) == 0

            state = AgentState(system_prompt="test")
            app.event_log.append(TextDelta(text="hello"), state)
            assert len(app.event_log) == 1

    @pytest.mark.asyncio
    async def test_chat_renders_appended_events(self, app):
        """ChatPanel displays events after append."""
        async with app.run_test() as pilot:
            state = AgentState(system_prompt="test", turn=1)
            app.event_log.append(TextDelta(text="hello world"), state)
            app._on_new_event()
            await pilot.pause()

            chat = app.query_one("#chat-panel", ChatPanel)
            # Should have 1 block (merged text) mounted as a Static widget
            assert len(chat._blocks) == 1
