# Lua Hooks Guide

The agent loop has **11 hook points** that fire at fixed positions in every
turn. Hooks are Lua functions loaded from disk. You write them, the Python
loop calls them, and the agent can rewrite them at runtime to improve itself.

## Two-Layer System

```
~/.config/agent/hooks.lua     ← Global: your defaults across all projects
./lua/hooks.lua                ← Project: project-specific overrides
```

Last definition wins. If both files define `should_stop`, the project version
is used.

---

## Quick Start

Edit `lua/hooks.lua` in your project. All hooks default to pass-through.
Override only the functions you need:

```lua
-- Example: stop after $1 in tokens
function should_stop(state)
    local cost = (state.total_input_tokens * 3 + state.total_output_tokens * 15) / 1000000
    return cost > 1.0
end
```

The agent can also modify hooks at runtime using the `update_hooks` tool
(see [Self-Improvement](#self-improvement-loop) below).

---

## Architecture

```
┌─ Agent Loop ────────────────────────────────────────────────┐
│                                                              │
│  while turn < max_turns:                                     │
│    ├── on_before_model(state)          adjust config         │
│    ├── inject_messages(state)          add reflection/memory │
│    │                                                         │
│    ├── [STREAM MODEL RESPONSE]                               │
│    │                                                         │
│    ├── on_after_model(state, output)   see response          │
│    ├── on_turn_complete(state, info)   quality signal        │
│    │                                                         │
│    ├── if no tool calls → AgentDone                          │
│    │                                                         │
│    ├── should_stop(state)              force stop?           │
│    ├── on_before_tools(state, info)    filter tools          │
│    ├── [EXECUTE TOOLS]                                       │
│    ├── on_after_tools(state, results)  see outcomes          │
│    ├── on_turn_complete(state, info)   quality signal        │
│    └── loop                                                  │
│                                                              │
│  on prompt_too_long:                                         │
│    └── on_compact(state)               custom compaction     │
│  on API error:                                               │
│    └── on_error(state, error_msg)      retry/abort           │
│                                                              │
│  UI rendering:                                               │
│    ├── on_ui_status(state)             custom status bar     │
│    └── on_ui_render(state, event)      style overrides       │
└──────────────────────────────────────────────────────────────┘
```

---

## State Reference

Every hook receives a `state` table:

```lua
state = {
    -- Loop position
    turn                = 3,
    max_turns           = 100,
    message_count       = 12,
    transition_reason   = "next_turn",

    -- Model config
    model               = "claude-sonnet-4-20250514",
    max_tokens          = 16384,
    effective_max_tokens = 16384,
    system_prompt       = "You are ...",

    -- Token usage (cumulative)
    total_input_tokens  = 5000,
    total_output_tokens = 2000,

    -- Recovery state
    max_output_retries  = 0,
    api_retry_count     = 0,

    -- Control
    interrupted         = false,

    -- Message history (JSON strings)
    messages_json       = "[ ... ]",   -- full history, max 50KB
    last_messages_json  = "[ ... ]",   -- last 10 messages, max 20KB
}
```

### Modifiable Fields

Hooks that return a state table can change these fields:

| Field | Type | Effect |
|-------|------|--------|
| `model` | string | Switch model for next API call |
| `max_tokens` | number | Raise/lower output token limit |
| `max_turns` | number | Extend or cut the loop |
| `system_prompt` | string | Rewrite the system prompt |
| `interrupted` | boolean | Set `true` to stop immediately |

### Message History

`messages_json` and `last_messages_json` are JSON strings containing the
full Anthropic API message format. Parse with `cjson` or string matching:

```lua
-- Quick pattern check (no parsing needed)
if string.find(state.last_messages_json, '"is_error":true') then
    -- Recent tool errors detected
end

-- Full parsing (requires cjson)
local cjson = require("cjson")
local msgs = cjson.decode(state.last_messages_json)
for _, msg in ipairs(msgs) do
    print(msg.role)
end
```

---

## Hook Reference

### `on_before_model(state) → state`

Called before each API call. Modify config for this turn.

```lua
function on_before_model(state)
    -- Use cheap model for exploration, expensive for coding
    if state.turn <= 3 then
        state.model = "claude-haiku-4-5-20251001"
    end
    return state
end
```

### `on_after_model(state, output) → state`

Called after the model responds, before tool execution.

`output` table:
- `output.text` — the model's text response
- `output.tool_call_count` — number of tool calls (0 = final answer)
- `output.tool_calls_json` — JSON: `[{"name": "bash", "input": "..."}, ...]`

```lua
function on_after_model(state, output)
    if output.tool_call_count > 5 then
        print("[hooks] Many tool calls, model may be struggling")
    end
    return state
end
```

### `on_before_tools(state, tools_info) → indices | nil`

Called before tool execution. Filter or reorder tools.

`tools_info` table:
- `tools_info.count` — number of tools
- `tools_info.tools_json` — JSON: `[{"name": "bash", "input_json": "..."}, ...]`

Return `nil` to keep all, or a table of 1-based indices: `{1, 3}`.

```lua
function on_before_tools(state, tools_info)
    -- Block dangerous commands
    if string.find(tools_info.tools_json, "rm %-rf") then
        return {}  -- skip all tools this turn
    end
    return nil
end
```

### `on_after_tools(state, results_info) → state`

Called after all tools complete.

`results_info` table:
- `results_info.count` — number of results
- `results_info.results_json` — JSON: `[{"name": "bash", "output": "...", "is_error": true, "was_truncated": false}, ...]`

```lua
function on_after_tools(state, results_info)
    local _, errors = string.gsub(results_info.results_json, '"is_error":true', '')
    if errors > 0 then
        print("[hooks] " .. errors .. " tool errors this turn")
    end
    return state
end
```

### `should_stop(state) → boolean`

Called after model returns tool calls, before executing them.
Return `true` to stop (tools are NOT executed).

```lua
function should_stop(state)
    local total = state.total_input_tokens + state.total_output_tokens
    return total > 500000  -- hard token budget
end
```

### `on_error(state, error_msg) → string`

Called on API errors not handled by built-in recovery.

Return `"retry"`, `"skip"`, or `"abort"`.

```lua
local retry_count = 0

function on_error(state, error_msg)
    retry_count = retry_count + 1
    if retry_count <= 3 then return "retry" end
    return "abort"
end
```

### `inject_messages(state) → JSON string | nil`

Called before each API call, after `on_before_model`. Inject messages into
the conversation (reflection, planning, memory).

```lua
function inject_messages(state)
    if state.turn > 1 and state.turn % 5 == 0 then
        return '[ {"role": "user", "content": "Pause. Is your current approach working? Should you try something different?"} ]'
    end
    return nil
end
```

### `on_compact(state) → JSON string | nil`

Called when the context window is full (413 error). Return custom compacted
messages or `nil` for default (model-generated summary + recent messages).

```lua
function on_compact(state)
    -- Default compaction is usually fine
    return nil
end
```

### `on_turn_complete(state, turn_info) → table | nil`

Called after every complete turn. This is the **self-improvement signal**.

`turn_info` table:
- `turn_info.turn` — turn number
- `turn_info.had_tool_calls` — boolean
- `turn_info.tool_error_count` — number of failed tools
- `turn_info.tool_names` — comma-separated tool names used
- `turn_info.text_length` — length of model's text response
- `turn_info.stop_reason` — `"end_turn"`, `"max_tokens"`, etc.

Return `nil` for no action, or a table to suggest self-improvement:

```lua
local error_streak = 0

function on_turn_complete(state, turn_info)
    if turn_info.tool_error_count > 0 then
        error_streak = error_streak + 1
    else
        error_streak = 0
    end

    if error_streak >= 3 then
        return {
            improve = true,
            reason = "3+ consecutive turns with tool errors",
            suggestion = "Update on_before_tools to skip the failing pattern"
        }
    end
    return nil
end
```

When `improve = true`, the agent receives a message suggesting it use the
`update_hooks` tool to fix the problem.

### `on_ui_status(state) → string | nil`

Called before each status bar refresh. Return custom status text.

```lua
function on_ui_status(state)
    local cost = (state.total_input_tokens * 3 + state.total_output_tokens * 15) / 1000000
    return string.format("Cost: $%.4f", cost)
end
```

### `on_ui_render(state, event) → table | nil`

Called before rendering each event. Return style overrides.

`event` table: `type`, `name`, `elapsed_ms`

```lua
function on_ui_render(state, event)
    if event.type == "tool_result" and event.elapsed_ms > 3000 then
        return { style = "bold red", prefix = "SLOW" }
    end
    return nil
end
```

---

## The `update_hooks` Tool

The agent has a built-in tool called `update_hooks` that lets it read and
modify its own Lua hooks at runtime. This is what makes self-improvement
possible.

### Actions

**Read current hooks:**
```
update_hooks(action="read")
→ Returns the full content of lua/hooks.lua
```

**Replace entire file:**
```
update_hooks(action="write", content="function on_before_model(state)...")
→ Validates Lua syntax, creates backup, writes file, hot-reloads
```

**Patch a single function:**
```
update_hooks(action="patch", function_name="should_stop", content="function should_stop(state)\n    return state.turn > 50\nend")
→ Finds and replaces just that function, validates, backups, hot-reloads
```

### Safety

- **Syntax validation**: Bad Lua is rejected before saving
- **Backups**: Every write creates `lua/.hook_backups/hooks_YYYYMMDD_HHMMSS.lua`
- **Hot-reload**: Changes take effect immediately (next hook call uses new code)
- **Lua-level state preserved**: Variables defined in the file are re-initialized on reload, but the Lua VM persists

---

## Self-Improvement Loop

The complete cycle:

```
1. Agent runs turns normally
2. on_turn_complete() evaluates each turn (error rates, patterns, quality)
3. If it detects a problem → returns {improve=true, reason, suggestion}
4. Loop injects a message: "Consider using update_hooks tool to improve"
5. Agent reads current hooks with update_hooks(action="read")
6. Agent writes improved hooks with update_hooks(action="patch", ...)
7. Hooks are hot-reloaded immediately
8. Next turn uses improved behavior
```

### Example: Error Streak → Auto-Fix

Starting hooks:
```lua
function on_turn_complete(state, turn_info)
    -- Track consecutive errors (Lua variable persists across calls)
    if turn_info.tool_error_count > 0 then
        error_streak = (error_streak or 0) + 1
    else
        error_streak = 0
    end

    if error_streak >= 3 then
        return {
            improve = true,
            reason = error_streak .. " consecutive turns with tool errors",
            suggestion = "The bash tool keeps failing. Consider injecting a message asking the model to read error output carefully before retrying."
        }
    end
    return nil
end
```

After the agent sees this signal, it might patch `inject_messages`:
```lua
function inject_messages(state)
    if error_streak and error_streak >= 2 then
        return '[ {"role": "user", "content": "Your last tool calls had errors. Read the error output carefully and try a different approach instead of retrying the same command."} ]'
    end
    return nil
end
```

The agent wrote this itself — the hooks now prevent repeated failures.

---

## Recipes

### Cost Budget Tracker

```lua
local budget = 1.00  -- $1 budget

function on_ui_status(state)
    local cost = (state.total_input_tokens * 3 + state.total_output_tokens * 15) / 1000000
    return string.format("Budget: $%.2f / $%.2f", cost, budget)
end

function should_stop(state)
    local cost = (state.total_input_tokens * 3 + state.total_output_tokens * 15) / 1000000
    return cost > budget
end
```

### Auto-Reflection After N Turns

```lua
function inject_messages(state)
    if state.turn > 1 and state.turn % 5 == 0 then
        return '[ {"role": "user", "content": "Step back. Summarize what you have accomplished and what remains. Are you on the right track?"} ]'
    end
    return nil
end
```

### Model Switching for Complex Tasks

```lua
function on_before_model(state)
    if state.turn <= 3 then
        -- Explore with cheap model
        state.model = "claude-haiku-4-5-20251001"
    elseif state.message_count > 30 then
        -- Long task, upgrade to Opus
        state.model = "claude-opus-4-20250514"
    else
        state.model = "claude-sonnet-4-20250514"
    end
    return state
end
```

### System Prompt Evolution

```lua
local insights = {}

function on_after_tools(state, results_info)
    if string.find(results_info.results_json, "pytest") then
        insights["pytest"] = true
    end
    if string.find(results_info.results_json, "tsconfig") then
        insights["typescript"] = true
    end
    return state
end

function on_before_model(state)
    local extra = ""
    if insights["pytest"] then extra = extra .. "\nUses pytest." end
    if insights["typescript"] then extra = extra .. "\nTypeScript project." end

    if #extra > 0 and not string.find(state.system_prompt, "LEARNED") then
        state.system_prompt = state.system_prompt .. "\n--- LEARNED ---" .. extra
    end
    return state
end
```

### Escalating Autonomy

```lua
local successes = 0

function on_after_tools(state, results_info)
    local _, errors = string.gsub(results_info.results_json, '"is_error":true', '')
    if errors == 0 then
        successes = successes + 1
    else
        successes = 0
    end

    if successes >= 5 and state.max_turns < 200 then
        state.max_turns = 200
    end
    return state
end
```

### Slow Tool Highlighting

```lua
function on_ui_render(state, event)
    if event.type == "tool_result" and event.elapsed_ms and event.elapsed_ms > 5000 then
        return { style = "bold yellow", prefix = "SLOW" }
    end
    return nil
end
```

---

## Paths & Config

| Item | Path |
|------|------|
| Global hooks | `~/.config/agent/hooks.lua` |
| Project hooks | `./lua/hooks.lua` |
| Backups | `./lua/.hook_backups/hooks_YYYYMMDD_HHMMSS.lua` |
| Sessions | `~/.config/agent/sessions/{name}.json` |

### Loading Order

1. Global hooks loaded first (base layer)
2. Project hooks loaded second (overrides global functions)
3. On hot-reload: only the reloaded file is re-executed

### Hot-Reload

- **Via agent**: `update_hooks` tool auto-reloads after write/patch
- **Via CLI**: `/hooks lua/hooks.lua` to manually reload
- **Programmatic**: `hooks.reload(path)` or `hooks.reload_all()`

### Safety

- Hook errors never crash the loop — caught and logged, defaults used
- Lua syntax validated before saving (via `update_hooks` tool)
- JSON fields truncated (50KB full history, 20KB last 10 messages, 4KB per field)
- File I/O is possible from Lua (`io.open`) — feature for cross-session learning, risk for untrusted code
