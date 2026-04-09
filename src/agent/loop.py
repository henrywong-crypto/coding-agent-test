"""Core agent loop — async generator with immutable state and error recovery.

Matches Claude Code's query.ts patterns:
  - Immutable state: new AgentState created at each continue site
  - Transition reasons: each continue documents why the loop retried
  - Error recovery: max_output_tokens (escalate → multi-turn recovery),
    API errors (retry with backoff), prompt_too_long (placeholder for compact)
  - Guard resets: recovery counters reset on successful tool turns
  - Lua hooks: extension points at every decision boundary

Flow per turn:
  1. Lua: on_before_model(state)
  2. Stream model response → yield TextDelta / ThinkingDelta / ToolCallStart
  3. Update state with token usage (immutable)
  4. Lua: on_after_model(state, response)
  5. If no tool calls:
     a. Check for max_output_tokens → escalate or recovery loop
     b. Check for prompt_too_long → error (compact placeholder)
     c. Otherwise → yield AgentDone("completed")
  6. Lua: should_stop(state) → can force early exit
  7. Lua: on_before_tools(state, tool_calls)
  8. Execute tools (batched) → yield ToolResult / ToolProgress
  9. Lua: on_after_tools(state, results)
  10. Create new state with next_turn_reset(), loop
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from agent.events import (
    AgentDone,
    ErrorRecovery,
    Event,
    ModelStart,
    PermissionRequest,
    ToolCallStart,
    ToolResult,
    TurnComplete,
)
from agent.lua_hooks import LuaHooks
from agent.model import ModelResponse, stream_model
from agent.state import (
    ESCALATED_MAX_TOKENS,
    MAX_API_RETRIES,
    MAX_OUTPUT_TOKENS_RECOVERY_LIMIT,
    AgentState,
    Transition,
)
from agent.tools import ToolSpec
from agent.tools.executor import ToolCall, execute_tool_calls
from agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_assistant_message(
    content_blocks: list[dict[str, Any]],
    tool_calls: list[ToolCallStart],
) -> dict[str, Any]:
    """Build an assistant message dict for the conversation history."""
    content: list[dict[str, Any]] = []

    for block in content_blocks:
        if block["type"] == "text":
            content.append({"type": "text", "text": block.get("text", "")})
        elif block["type"] == "thinking":
            content.append(
                {
                    "type": "thinking",
                    "thinking": block.get("thinking", ""),
                }
            )
        elif block["type"] == "tool_use":
            import json

            try:
                input_data = json.loads(block.get("input_json", "{}"))
            except json.JSONDecodeError:
                input_data = {}
            content.append(
                {
                    "type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "input": input_data,
                }
            )

    return {"role": "assistant", "content": content}


def _extract_text(assistant_msg: dict[str, Any]) -> str | None:
    """Extract the final text content from an assistant message."""
    texts = []
    for block in assistant_msg.get("content", []):
        if block.get("type") == "text":
            texts.append(block["text"])
    return "\n".join(texts) if texts else None


def _is_prompt_too_long(exc: anthropic.APIStatusError) -> bool:
    """Check if the error is a prompt-too-long (413 or similar)."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", {})
        if isinstance(err, dict) and "prompt is too long" in err.get("message", "").lower():
            return True
    return exc.status_code == 413


def _is_retryable(exc: anthropic.APIStatusError) -> bool:
    """Check if the API error is transient and retryable (429, 529)."""
    return exc.status_code in (429, 529)


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff: 1s, 2s, 4s, ..."""
    return min(2 ** attempt, 30.0)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


async def agent_loop(
    prompt: str | list[dict[str, Any]],
    *,
    state: AgentState,
    tools: ToolRegistry,
    client: anthropic.AsyncAnthropic,
    hooks: LuaHooks | None = None,
    state_out: list[AgentState] | None = None,
    permission_context: Any | None = None,
    interrupt_flag: Any | None = None,
) -> AsyncIterator[Event]:
    """Core agent loop. Async generator yielding Event objects.

    Args:
        prompt: User message (string or content blocks).
        state: Initial agent state (will not be mutated — new states created).
        tools: Registry of available tools.
        client: Anthropic async client.
        hooks: Optional Lua hooks for extension points.
        state_out: Optional list — if provided, the final AgentState (with full
            message history) is appended here when the generator completes.
        permission_context: Optional PermissionContext for tool approval.

    Yields:
        Event objects: ModelStart, TextDelta, ThinkingDelta, ToolCallStart,
        ToolResult, ToolProgress, TurnComplete, ErrorRecovery, AgentDone,
        PermissionRequest.
    """
    # Mutable holder for the inner generator to write final state into
    _state_holder: list[AgentState] = []

    async for event in _agent_loop_impl(
        prompt, state=state, tools=tools, client=client, hooks=hooks,
        _state_holder=_state_holder, permission_context=permission_context,
        interrupt_flag=interrupt_flag,
    ):
        yield event

    if state_out is not None and _state_holder:
        state_out.append(_state_holder[-1])


async def _agent_loop_impl(
    prompt: str | list[dict[str, Any]],
    *,
    state: AgentState,
    tools: ToolRegistry,
    client: anthropic.AsyncAnthropic,
    hooks: LuaHooks | None = None,
    _state_holder: list[AgentState] | None = None,
    permission_context: Any | None = None,
    interrupt_flag: Any | None = None,
) -> AsyncIterator[Event]:
    # Add initial user message
    if isinstance(prompt, str):
        state = state.next(messages=[*state.messages, {"role": "user", "content": prompt}])
    else:
        state = state.next(messages=[*state.messages, {"role": "user", "content": prompt}])

    tool_specs: list[ToolSpec] = tools.get_specs()

    while state.turn < state.max_turns and not state.interrupted:
        # Check external interrupt flag (set by UI Ctrl+C / Escape)
        if interrupt_flag is not None and interrupt_flag.is_set():
            yield AgentDone(reason="interrupted", final_text="")
            if _state_holder is not None:
                _state_holder.append(state)
            return

        state = state.next(turn=state.turn + 1)

        # ------ Hook: before model ------
        if hooks and hooks.available:
            state = hooks.on_before_model(state)

            # Hook: inject_messages — Lua can add reflection/planning/memory
            injected = hooks.inject_messages(state)
            if injected:
                state = state.next(messages=[*state.messages, *injected])

        yield ModelStart(turn=state.turn)

        # ------ Proactive compaction — avoid wasted 413 round-trips ------
        estimated_tokens = sum(len(str(m)) for m in state.messages) // 4
        context_limit = 180_000  # ~80% of 200K context window
        if estimated_tokens > context_limit and not state.has_attempted_compact:
            from agent.compact import compact_messages
            try:
                compacted = await compact_messages(state.messages, client)
                if compacted is not None and len(compacted) < len(state.messages):
                    state = state.next(
                        messages=compacted,
                        has_attempted_compact=True,
                    )
                    yield ErrorRecovery(
                        error_type="proactive_compact", attempt=0, action="compact"
                    )
            except Exception as compact_exc:
                logger.warning("Proactive compaction failed: %s", compact_exc)

        # ------ Stream model response ------
        model_response: ModelResponse | None = None
        tool_call_events: list[ToolCallStart] = []

        try:
            async for event in stream_model(client, state, tool_specs):
                if isinstance(event, ModelResponse):
                    model_response = event
                else:
                    yield event
                    if isinstance(event, ToolCallStart):
                        tool_call_events.append(event)

        except anthropic.APIStatusError as exc:
            # --- Prompt too long (413) → compact and retry ---
            if _is_prompt_too_long(exc):
                if not state.has_attempted_compact:
                    yield ErrorRecovery(
                        error_type="prompt_too_long", attempt=0, action="compact"
                    )
                    # Let Lua override compaction if it has on_compact hook
                    compacted = None
                    if hooks and hooks.available:
                        compacted = hooks.on_compact(state)

                    if compacted is None:
                        # Default compaction: summarize old messages
                        from agent.compact import compact_messages

                        try:
                            compacted = await compact_messages(
                                state.messages, client
                            )
                        except Exception as compact_exc:
                            logger.warning("Compaction failed: %s", compact_exc)

                    if compacted is not None and len(compacted) < len(state.messages):
                        state = state.next(
                            messages=compacted,
                            has_attempted_compact=True,
                            turn=state.turn - 1,  # undo increment to retry
                            transition=Transition(reason="compaction"),
                        )
                        continue  # Retry with compacted history

                # Compaction failed or already attempted
                yield ErrorRecovery(
                    error_type="prompt_too_long", attempt=0, action="abort"
                )
                yield AgentDone(reason="prompt_too_long", final_text=str(exc))
                if _state_holder is not None:
                    _state_holder.append(state)
                return

            # --- Retryable API errors (429/529) ---
            if _is_retryable(exc) and state.api_retry_count < MAX_API_RETRIES:
                delay = _backoff_delay(state.api_retry_count)
                yield ErrorRecovery(
                    error_type="rate_limit" if exc.status_code == 429 else "overloaded",
                    attempt=state.api_retry_count + 1,
                    action="retry",
                )
                await asyncio.sleep(delay)
                state = state.next(
                    turn=state.turn - 1,  # undo increment to retry same turn
                    api_retry_count=state.api_retry_count + 1,
                    transition=Transition(
                        reason="api_retry", attempt=state.api_retry_count + 1
                    ),
                )
                continue

            # --- Model fallback on persistent 529 (overloaded) ---
            if (
                _is_retryable(exc)
                and exc.status_code == 529
                and state.fallback_model
                and state.model != state.fallback_model
            ):
                yield ErrorRecovery(
                    error_type="overloaded",
                    attempt=state.api_retry_count,
                    action="fallback",
                )
                state = state.next(
                    model=state.fallback_model,
                    turn=state.turn - 1,
                    api_retry_count=0,
                    transition=Transition(reason="model_fallback"),
                )
                continue

            # --- Lua hook can override error handling ---
            if hooks and hooks.available:
                action = hooks.on_error(state, exc)
                if action == "retry" and state.turn < state.max_turns:
                    state = state.next(
                        turn=state.turn - 1,
                        transition=Transition(reason="api_retry"),
                    )
                    continue

            logger.error("API error: %s", exc)
            yield AgentDone(reason="error", final_text=str(exc))
            if _state_holder is not None:
                _state_holder.append(state)
            return

        except Exception as exc:
            logger.error("Unexpected error during model call: %s", exc)
            yield AgentDone(reason="error", final_text=str(exc))
            if _state_holder is not None:
                _state_holder.append(state)
            return

        if model_response is None:
            yield AgentDone(reason="error", final_text="No response from model")
            if _state_holder is not None:
                _state_holder.append(state)
            return

        # ------ Update state with token usage (immutable) ------
        state = state.next(
            total_input_tokens=state.total_input_tokens + model_response.input_tokens,
            total_output_tokens=state.total_output_tokens + model_response.output_tokens,
        )

        # ------ Build assistant message for history ------
        assistant_msg = _build_assistant_message(
            model_response.content_blocks,
            model_response.tool_calls,
        )
        state = state.next(messages=[*state.messages, assistant_msg])

        # ------ Hook: after model ------
        if hooks and hooks.available:
            state = hooks.on_after_model(state, assistant_msg)

        has_tool_calls = bool(tool_call_events)
        yield TurnComplete(turn=state.turn, has_tool_calls=has_tool_calls)

        # ------ Hook: on_turn_complete for no-tool-call turns ------
        if not has_tool_calls and hooks and hooks.available:
            turn_info = {
                "turn": state.turn,
                "had_tool_calls": False,
                "tool_error_count": 0,
                "tool_names": "",
                "text_length": len(_extract_text(assistant_msg) or ""),
                "stop_reason": model_response.stop_reason or "",
            }
            hooks.on_turn_complete(state, turn_info)

        # ======================================================================
        # No tool calls path — check recovery or complete
        # (Like Claude Code query.ts lines 1062-1357)
        # ======================================================================
        if not has_tool_calls:
            # --- Max output tokens recovery ---
            # Like Claude Code: escalate → multi-turn recovery → give up
            if model_response.stop_reason == "max_tokens":
                # Stage 1: Escalate to higher limit (one-shot)
                if state.max_output_tokens_override is None:
                    yield ErrorRecovery(
                        error_type="max_output_tokens",
                        attempt=0,
                        action="escalate",
                    )
                    state = state.next(
                        # Remove the assistant message (retry will produce new one)
                        messages=state.messages[:-1],
                        turn=state.turn - 1,
                        max_output_tokens_override=ESCALATED_MAX_TOKENS,
                        transition=Transition(reason="max_output_tokens_escalate"),
                    )
                    continue

                # Stage 2: Multi-turn recovery with continuation message
                if state.max_output_retries < MAX_OUTPUT_TOKENS_RECOVERY_LIMIT:
                    recovery_msg = {
                        "role": "user",
                        "content": (
                            "Output token limit reached. Continue exactly where you "
                            "left off — no apology, no recap, no restart."
                        ),
                    }
                    yield ErrorRecovery(
                        error_type="max_output_tokens",
                        attempt=state.max_output_retries + 1,
                        action="recovery",
                    )
                    state = state.next(
                        messages=[*state.messages, recovery_msg],
                        max_output_retries=state.max_output_retries + 1,
                        transition=Transition(
                            reason="max_output_tokens_recovery",
                            attempt=state.max_output_retries + 1,
                        ),
                    )
                    continue

                # Exhausted — fall through to completed

            final_text = _extract_text(assistant_msg)
            yield AgentDone(reason="completed", final_text=final_text)
            if _state_holder is not None:
                _state_holder.append(state)
            return

        # ======================================================================
        # Tool calls path — execute tools and loop
        # (Like Claude Code query.ts lines 1360-1728)
        # ======================================================================

        # ------ Hook: should_stop override ------
        if hooks and hooks.available and hooks.should_stop(state):
            final_text = _extract_text(assistant_msg)
            yield AgentDone(reason="completed", final_text=final_text)
            if _state_holder is not None:
                _state_holder.append(state)
            return

        # ------ Hook: before tools ------
        if hooks and hooks.available:
            tool_call_events = hooks.on_before_tools(state, tool_call_events)

        # ------ Execute tools (with permission checks) ------
        parsed_calls = [
            ToolCall(
                tool_use_id=tc.tool_use_id,
                name=tc.name,
                input=tc.input,
            )
            for tc in tool_call_events
        ]

        # Permission check: filter calls through permission system
        if permission_context is not None:
            from agent.permissions import PermissionBehavior, check_permission
            approved_calls: list[ToolCall] = []
            for tc in parsed_calls:
                tool = tools.get(tc.name)
                # Get tool-specific permission result
                tool_perm = None
                if tool and hasattr(tool, "check_permissions"):
                    tool_perm = tool.check_permissions(tc.input, permission_context)

                content = ""
                if tool and hasattr(tool, "get_permission_content"):
                    content = tool.get_permission_content(tc.input)

                tool_read_only = getattr(tool, "is_read_only", False) if tool else False
                result = check_permission(
                    tc.name, content, permission_context,
                    tool_permission=tool_perm,
                    is_read_only=tool_read_only,
                )

                if result.behavior == PermissionBehavior.DENY:
                    yield ToolResult(
                        tool_use_id=tc.tool_use_id,
                        name=tc.name,
                        output=f"Permission denied: {result.reason}",
                        is_error=True,
                    )
                elif result.behavior == PermissionBehavior.ASK:
                    # Yield permission request — UI will show dialog
                    yield PermissionRequest(
                        tool_use_id=tc.tool_use_id,
                        tool_name=tc.name,
                        tool_input=tc.input,
                        reason=result.reason,
                        path=content if content else None,
                    )
                    # Wait for user decision (blocks until UI responds)
                    allowed = await permission_context.wait_for_decision(tc.tool_use_id)
                    if allowed:
                        approved_calls.append(tc)
                    else:
                        yield ToolResult(
                            tool_use_id=tc.tool_use_id,
                            name=tc.name,
                            output=f"Permission denied by user",
                            is_error=True,
                        )
                else:
                    approved_calls.append(tc)
            parsed_calls = approved_calls

        tool_results: list[ToolResult] = []
        async for result in execute_tool_calls(parsed_calls, tools):
            yield result
            if isinstance(result, ToolResult):
                tool_results.append(result)

        # ------ Hook: after tools ------
        if hooks and hooks.available:
            state = hooks.on_after_tools(state, tool_results)

        # ------ Hook: on_turn_complete (self-improvement signal) ------
        if hooks and hooks.available:
            tool_error_count = sum(1 for r in tool_results if r.is_error)
            tool_names = ", ".join(r.name for r in tool_results)
            turn_info = {
                "turn": state.turn,
                "had_tool_calls": True,
                "tool_error_count": tool_error_count,
                "tool_names": tool_names,
                "text_length": len(_extract_text(assistant_msg) or ""),
                "stop_reason": model_response.stop_reason or "",
            }
            improvement = hooks.on_turn_complete(state, turn_info)
            if improvement and improvement.get("improve"):
                # Inject a self-improvement suggestion as a system-level note
                # The agent's update_hooks tool will act on this
                suggestion = improvement.get("suggestion", "")
                reason = improvement.get("reason", "")
                if suggestion:
                    improve_msg = {
                        "role": "user",
                        "content": (
                            f"[Self-improvement signal from hooks]\n"
                            f"Reason: {reason}\n"
                            f"Suggestion: {suggestion}\n"
                            f"Consider using the update_hooks tool to improve your behavior."
                        ),
                    }
                    state = state.next(messages=[*state.messages, improve_msg])

        # ------ Append tool results to conversation ------
        tool_result_content: list[dict[str, Any]] = []
        for result in tool_results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": result.tool_use_id,
                "content": result.output,
            }
            if result.is_error:
                block["is_error"] = True
            tool_result_content.append(block)

        # ------ Create new state for next turn (reset recovery guards) ------
        state = state.next_turn_reset(
            messages=[*state.messages, {"role": "user", "content": tool_result_content}],
            turn=state.turn,  # keep current turn (will be incremented at loop top)
        )

    # ------ Loop exhausted ------
    if state.interrupted:
        yield AgentDone(reason="interrupted")
    else:
        yield AgentDone(reason="max_turns")

    # Expose final state to wrapper
    if _state_holder is not None:
        _state_holder.append(state)
