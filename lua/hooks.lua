-- Default agent loop hooks (pass-through).
-- Override any function to customize loop behavior.
-- The agent can rewrite this file at runtime to improve itself.
--
-- Two layers: ~/.config/agent/hooks.lua (global) and ./lua/hooks.lua (project)
-- Project overrides global (last definition wins).

------------------------------------------------------------
-- HOOK: on_before_model(state) -> state
--
-- Called before each API call. Can modify:
--   state.model          (switch models mid-run)
--   state.max_tokens     (raise/lower output limit)
--   state.max_turns      (extend or cut the loop)
--   state.system_prompt  (rewrite the system prompt!)
--   state.interrupted    (force-stop)
--
-- Also receives: state.turn, state.total_input_tokens,
--   state.total_output_tokens, state.message_count,
--   state.transition_reason
------------------------------------------------------------
function on_before_model(state)
    return state
end

------------------------------------------------------------
-- HOOK: on_after_model(state, output) -> state
--
-- Called after model responds. output table contains:
--   output.text              (the model's text response)
--   output.tool_call_count   (number of tool calls)
--   output.tool_calls_json   (JSON: [{name, input}, ...])
--
-- Can modify same fields as on_before_model.
------------------------------------------------------------
function on_after_model(state, output)
    return state
end

------------------------------------------------------------
-- HOOK: on_before_tools(state, tools_info) -> indices or nil
--
-- Called before tool execution. tools_info contains:
--   tools_info.count         (number of tools)
--   tools_info.tools_json    (JSON: [{name, input_json}, ...])
--
-- Return: Lua table of 1-based indices to keep, or nil for all.
-- Example: return {1, 3} to skip tool #2
------------------------------------------------------------
function on_before_tools(state, tools_info)
    return nil  -- keep all tools
end

------------------------------------------------------------
-- HOOK: on_after_tools(state, results_info) -> state
--
-- Called after tools complete. results_info contains:
--   results_info.count          (number of results)
--   results_info.results_json   (JSON: [{name, output, is_error, was_truncated}, ...])
--
-- Can modify same fields as on_before_model.
------------------------------------------------------------
function on_after_tools(state, results_info)
    return state
end

------------------------------------------------------------
-- HOOK: should_stop(state) -> boolean
--
-- Called after model returns tool calls, before executing them.
-- Return true to force-stop the loop (agent yields AgentDone).
------------------------------------------------------------
function should_stop(state)
    return false
end

------------------------------------------------------------
-- HOOK: on_error(state, error_msg) -> string
--
-- Called when an API error occurs.
-- Return "retry", "skip", or "abort".
------------------------------------------------------------
function on_error(state, error_msg)
    return "abort"
end

------------------------------------------------------------
-- HOOK: inject_messages(state) -> JSON string or nil
--
-- Called before each model call (after on_before_model).
-- Return a JSON string of messages to inject into the conversation.
-- This enables reflection, planning, and memory recall.
--
-- Example:
--   return '[ {"role": "user", "content": "Before proceeding, verify your approach."} ]'
------------------------------------------------------------
function inject_messages(state)
    -- state.messages_json: full conversation history as JSON
    -- state.last_messages_json: last 10 messages as JSON
    -- state.message_count: total message count
    --
    -- Example: inject reflection after several turns
    --   if state.turn > 5 then
    --       return '[ {"role": "user", "content": "Summarize what you have done so far."} ]'
    --   end
    return nil
end

------------------------------------------------------------
-- HOOK: on_compact(state) -> JSON string or nil
--
-- Called when the context window is full (prompt_too_long).
-- state.messages_json contains the full conversation history.
--
-- Return: a JSON string of compacted messages, or nil for default
-- (model-generated summary + recent messages).
--
-- Example: keep messages mentioning specific files
--   function on_compact(state)
--       -- Custom compaction logic here
--       -- Return nil to use default summarization
--       return nil
--   end
------------------------------------------------------------
function on_compact(state)
    return nil
end

------------------------------------------------------------
-- HOOK: on_turn_complete(state, turn_info) -> table or nil
--
-- Called after each complete turn (model response + tool execution).
-- This is the SELF-IMPROVEMENT feedback signal.
--
-- turn_info contains:
--   turn_info.turn           (current turn number)
--   turn_info.had_tool_calls (boolean)
--   turn_info.tool_error_count (number of failed tools)
--   turn_info.tool_names     (comma-separated tool names used)
--   turn_info.text_length    (length of model's text response)
--   turn_info.stop_reason    ("end_turn", "max_tokens", etc.)
--
-- Return a table to suggest self-improvement:
--   { improve = true, reason = "...", suggestion = "..." }
-- Return nil for no action.
--
-- Example: detect repeated tool failures and suggest hook changes
--   local error_streak = 0
--   function on_turn_complete(state, turn_info)
--       if turn_info.tool_error_count > 0 then
--           error_streak = error_streak + 1
--       else
--           error_streak = 0
--       end
--       if error_streak >= 3 then
--           return {
--               improve = true,
--               reason = "3+ consecutive turns with tool errors",
--               suggestion = "Update on_before_tools to skip the failing tool pattern, or inject a reflection message asking the model to try a different approach"
--           }
--       end
--       return nil
--   end
------------------------------------------------------------
function on_turn_complete(state, turn_info)
    return nil
end

------------------------------------------------------------
-- HOOK: on_ui_status(state) -> string or table or nil
--
-- Called before each status bar refresh.
-- Return a string for custom status text, or a table with:
--   { custom_status = "Budget: $0.42 left" }
-- Return nil for no custom status.
--
-- Example: cost budget tracker
--   local budget = 1.00
--   function on_ui_status(state)
--       local cost = (state.total_input_tokens * 3 + state.total_output_tokens * 15) / 1000000
--       return string.format("Budget: $%.2f left", budget - cost)
--   end
------------------------------------------------------------
function on_ui_status(state)
    return nil
end

------------------------------------------------------------
-- HOOK: on_ui_render(state, event) -> table or nil
--
-- Called before rendering each event in the chat panel.
-- event table contains:
--   event.type       ("text_delta", "tool_result", etc.)
--   event.name       (tool name, if applicable)
--   event.elapsed_ms (execution time, if applicable)
--
-- Return a table with display overrides:
--   { style = "bold red", prefix = "🐌 SLOW" }
-- Return nil for default rendering.
--
-- Example: highlight slow tools
--   function on_ui_render(state, event)
--       if event.type == "tool_result" and event.elapsed_ms > 3000 then
--           return { style = "bold red", prefix = "SLOW" }
--       end
--       return nil
--   end
------------------------------------------------------------
function on_ui_render(state, event)
    return nil
end
