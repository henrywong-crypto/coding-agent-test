"""Permission engine — rules, modes, and decision flow.

Matches Claude Code's permission system:
  - Permission modes: default, accept_edits, bypass, plan
  - Rule matching: allow/deny/ask with tool+pattern syntax
  - Decision flow: deny → tool check → safety → mode → allow rules → ask
  - Settings persistence: ~/.claude/settings.json allowedTools/blockedTools
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Permission modes
# ---------------------------------------------------------------------------


class PermissionMode(str, Enum):
    DEFAULT = "default"  # Ask for writes, allow reads in cwd
    ACCEPT_EDITS = "accept_edits"  # Auto-allow file edits in working dir
    BYPASS = "bypass"  # Allow everything (power user)
    PLAN = "plan"  # Read-only exploration


class PermissionBehavior(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


# ---------------------------------------------------------------------------
# Permission rules (from settings.json)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PermissionRule:
    """A permission rule like 'Bash(git *)' or 'Edit(*.py)'.

    tool_name: The tool to match (e.g., 'bash', 'edit_file')
    pattern: Optional content pattern (e.g., 'git *', '*.py')
    behavior: What to do when matched
    source: Where this rule came from
    """

    tool_name: str
    pattern: str | None = None
    behavior: PermissionBehavior = PermissionBehavior.ALLOW
    source: str = "settings"


@dataclass
class PermissionResult:
    """Result of a permission check."""

    behavior: PermissionBehavior
    rule: PermissionRule | None = None
    reason: str = ""
    safety_check: bool = False  # If True, cannot be bypassed


@dataclass
class PermissionContext:
    """Context for permission decisions.

    Includes a thread-safe mechanism for the agent loop (worker thread) to
    wait for a user decision from the UI (main thread).
    """

    mode: PermissionMode = PermissionMode.DEFAULT
    working_directory: str = field(default_factory=os.getcwd)
    allow_rules: list[PermissionRule] = field(default_factory=list)
    deny_rules: list[PermissionRule] = field(default_factory=list)
    session_allow_rules: list[PermissionRule] = field(default_factory=list)

    # Thread-safe decision bridge (worker thread ↔ UI thread)
    _pending_decisions: dict[str, bool] = field(default_factory=dict, repr=False)
    _decision_events: dict[str, "threading.Event"] = field(default_factory=dict, repr=False)

    async def wait_for_decision(self, tool_use_id: str) -> bool:
        """Wait for the UI to provide a permission decision.

        Called from the agent loop (worker thread's event loop).
        Returns True if allowed, False if denied.
        """
        import threading

        event = threading.Event()
        self._decision_events[tool_use_id] = event

        # Poll the threading.Event without blocking the asyncio loop
        while not event.is_set():
            await asyncio.sleep(0.05)

        allowed = self._pending_decisions.pop(tool_use_id, False)
        self._decision_events.pop(tool_use_id, None)
        return allowed

    def set_decision(self, tool_use_id: str, allowed: bool) -> None:
        """Provide a permission decision from the UI thread.

        Thread-safe — can be called from any thread.
        """
        self._pending_decisions[tool_use_id] = allowed
        event = self._decision_events.get(tool_use_id)
        if event:
            event.set()


# ---------------------------------------------------------------------------
# Rule parsing — "Bash(git *)" → PermissionRule
# ---------------------------------------------------------------------------

_RULE_PATTERN = re.compile(r"^(\w+)(?:\((.+)\))?$")

# Map Claude Code tool names to our tool names
_TOOL_NAME_ALIASES: dict[str, str] = {
    "Bash": "bash",
    "bash": "bash",
    "Read": "read_file",
    "read_file": "read_file",
    "Write": "write_file",
    "write_file": "write_file",
    "Edit": "edit_file",
    "edit_file": "edit_file",
    "Glob": "glob",
    "glob": "glob",
    "Grep": "grep",
    "grep": "grep",
    "UpdateHooks": "update_hooks",
    "update_hooks": "update_hooks",
}


def parse_rule(rule_str: str, behavior: PermissionBehavior, source: str = "settings") -> PermissionRule | None:
    """Parse a rule string like 'Bash(git *)' into a PermissionRule."""
    m = _RULE_PATTERN.match(rule_str.strip())
    if not m:
        logger.warning("Invalid permission rule: %s", rule_str)
        return None

    raw_name = m.group(1)
    pattern = m.group(2)  # None if no parens

    tool_name = _TOOL_NAME_ALIASES.get(raw_name, raw_name.lower())
    return PermissionRule(
        tool_name=tool_name,
        pattern=pattern,
        behavior=behavior,
        source=source,
    )


def load_rules_from_settings(settings: dict[str, Any]) -> tuple[list[PermissionRule], list[PermissionRule]]:
    """Load allow/deny rules from settings dict.

    Returns (allow_rules, deny_rules).
    """
    allow_rules: list[PermissionRule] = []
    deny_rules: list[PermissionRule] = []

    for rule_str in settings.get("allowedTools", []):
        rule = parse_rule(rule_str, PermissionBehavior.ALLOW, source="settings")
        if rule:
            allow_rules.append(rule)

    for rule_str in settings.get("blockedTools", []):
        rule = parse_rule(rule_str, PermissionBehavior.DENY, source="settings")
        if rule:
            deny_rules.append(rule)

    return allow_rules, deny_rules


# ---------------------------------------------------------------------------
# Rule matching
# ---------------------------------------------------------------------------


def _rule_matches_tool(rule: PermissionRule, tool_name: str) -> bool:
    """Check if a rule applies to a given tool."""
    return rule.tool_name == tool_name


def _rule_matches_content(rule: PermissionRule, content: str) -> bool:
    """Check if a rule's pattern matches the content (command, path, etc.)."""
    if rule.pattern is None:
        return True  # No pattern = matches entire tool
    return fnmatch.fnmatch(content, rule.pattern)


def find_matching_rule(
    rules: list[PermissionRule],
    tool_name: str,
    content: str = "",
) -> PermissionRule | None:
    """Find the first matching rule for a tool+content pair.

    Content is the relevant context:
      - For bash: the command string
      - For file tools: the file path
    """
    for rule in rules:
        if _rule_matches_tool(rule, tool_name):
            if _rule_matches_content(rule, content):
                return rule
    return None


# ---------------------------------------------------------------------------
# Core permission decision
# ---------------------------------------------------------------------------


def check_permission(
    tool_name: str,
    content: str,
    context: PermissionContext,
    *,
    tool_permission: PermissionResult | None = None,
    is_read_only: bool = False,
) -> PermissionResult:
    """Main permission decision function.

    Matches Claude Code's hasPermissionsToUseToolInner:
      1. Check deny rules → deny
      2. Check tool-specific permission → deny/safety
      3. Check safety (bypass-immune) → ask
      4. Check mode bypass → allow
      5. Check allow rules → allow
      6. Default → ask

    Args:
        tool_name: Name of the tool being called
        content: Relevant content (command string, file path, etc.)
        context: Permission context (mode, rules, cwd)
        tool_permission: Optional tool-specific permission result
    """
    # Step 1: Check deny rules
    deny_rule = find_matching_rule(context.deny_rules, tool_name, content)
    if deny_rule:
        return PermissionResult(
            behavior=PermissionBehavior.DENY,
            rule=deny_rule,
            reason=f"Blocked by rule: {deny_rule.tool_name}({deny_rule.pattern or '*'})",
        )

    # Step 2: Tool-specific permission check
    if tool_permission is not None:
        if tool_permission.behavior == PermissionBehavior.DENY:
            return tool_permission

        # Safety checks are bypass-immune
        if tool_permission.safety_check and tool_permission.behavior == PermissionBehavior.ASK:
            return tool_permission

    # Step 3: Mode bypass
    if context.mode == PermissionMode.BYPASS:
        return PermissionResult(
            behavior=PermissionBehavior.ALLOW,
            reason=f"Bypass mode",
        )

    # Step 3b: Plan mode — read-only only
    if context.mode == PermissionMode.PLAN and not is_read_only:
        return PermissionResult(
            behavior=PermissionBehavior.DENY,
            reason="Plan mode: only read-only operations allowed",
        )

    # Step 4: Check allow rules (settings + session)
    allow_rule = find_matching_rule(context.allow_rules, tool_name, content)
    if not allow_rule:
        allow_rule = find_matching_rule(context.session_allow_rules, tool_name, content)
    if allow_rule:
        return PermissionResult(
            behavior=PermissionBehavior.ALLOW,
            rule=allow_rule,
            reason=f"Allowed by rule: {allow_rule.tool_name}({allow_rule.pattern or '*'})",
        )

    # Step 5: Mode-specific defaults
    if context.mode == PermissionMode.ACCEPT_EDITS:
        # Accept edits mode: allow file operations in working directory
        from agent.permissions_path import is_in_working_directory

        if is_in_working_directory(content, context.working_directory):
            return PermissionResult(
                behavior=PermissionBehavior.ALLOW,
                reason="Accept edits mode + working directory",
            )

    # Step 6: Tool-specific result (ask/passthrough)
    if tool_permission is not None and tool_permission.behavior == PermissionBehavior.ASK:
        return tool_permission

    # Step 7: Default — ask
    return PermissionResult(
        behavior=PermissionBehavior.ASK,
        reason="No matching rule — requires approval",
    )


# ---------------------------------------------------------------------------
# Save rules to settings
# ---------------------------------------------------------------------------


def save_rule_to_settings(
    rule_str: str,
    behavior: PermissionBehavior,
    settings_path: str | None = None,
) -> None:
    """Save a new rule to ~/.claude/settings.json."""
    import json
    from pathlib import Path

    path = Path(settings_path) if settings_path else Path.home() / ".claude" / "settings.json"

    data: dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            pass

    if behavior == PermissionBehavior.ALLOW:
        key = "allowedTools"
    elif behavior == PermissionBehavior.DENY:
        key = "blockedTools"
    else:
        return

    rules = data.get(key, [])
    if rule_str not in rules:
        rules.append(rule_str)
        data[key] = rules
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
        logger.info("Saved permission rule: %s → %s", rule_str, behavior.value)
