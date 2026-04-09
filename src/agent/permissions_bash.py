"""Bash command validation for permission system.

Matches Claude Code's BashTool permission checks:
  - Compound command parsing (&&, ||, ;, |)
  - Wrapper stripping (timeout, nice, env, etc.)
  - Path extraction from commands
  - Read-only command classification
  - Dangerous removal detection
  - Max subcommand limit (prevent parsing explosion)
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from agent.permissions import PermissionBehavior, PermissionContext, PermissionResult
from agent.permissions_path import (
    check_read_path,
    check_write_path,
    is_dangerous_file,
    is_dangerous_removal_target,
    is_in_working_directory,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SUBCOMMANDS = 50

# Commands that only read — safe to auto-allow
READ_ONLY_COMMANDS: frozenset[str] = frozenset({
    # Search
    "find", "grep", "rg", "ag", "ack", "locate", "which", "whereis", "type",
    # Read
    "cat", "head", "tail", "less", "more", "wc", "stat", "file", "strings",
    "hexdump", "od", "base64", "nl", "diff", "md5sum", "sha256sum", "sha1sum",
    "readlink",
    # List
    "ls", "tree", "du", "df",
    # Process/system info
    "ps", "top", "htop", "uptime", "uname", "whoami", "id", "hostname",
    "pwd", "date", "env", "printenv",
    # Data processing (read-only)
    "sort", "uniq", "cut", "paste", "column", "tr", "awk", "sed",
    "jq", "yq", "xargs",
    # Version checks
    "python", "python3", "node", "npm", "cargo", "go", "java", "ruby",
    "git",  # git is mostly read-only (status, log, diff, etc.)
})

# Git subcommands that are write operations
GIT_WRITE_SUBCOMMANDS: frozenset[str] = frozenset({
    "push", "commit", "merge", "rebase", "reset", "checkout",
    "branch", "tag", "stash", "cherry-pick", "revert", "am",
    "clean", "rm", "mv", "add", "init", "clone", "pull", "fetch",
    "submodule",
})

# Commands that modify filesystem
WRITE_COMMANDS: frozenset[str] = frozenset({
    "rm", "rmdir", "mkdir", "touch", "mv", "cp", "ln",
    "chmod", "chown", "chgrp",
    "install", "pip", "pip3", "npm", "yarn", "pnpm", "cargo",
    "apt", "apt-get", "brew", "dnf", "yum", "pacman",
})

# Wrapper commands that should be stripped before analysis
WRAPPER_COMMANDS: frozenset[str] = frozenset({
    "timeout", "nice", "nohup", "time", "stdbuf", "env",
    "sudo", "doas",
})


# ---------------------------------------------------------------------------
# Command parsing
# ---------------------------------------------------------------------------


def split_compound_command(command: str) -> list[str]:
    """Split a compound shell command into subcommands.

    Splits on: &&, ||, ;, | (pipe)
    Returns individual subcommands stripped of whitespace.
    Caps at MAX_SUBCOMMANDS to prevent parsing explosion.
    """
    # Simple split on shell operators
    # This is a simplified version — Claude Code uses tree-sitter AST
    parts = re.split(r"\s*(?:&&|\|\||;|\|)\s*", command)
    subcommands = [p.strip() for p in parts if p.strip()]
    return subcommands[:MAX_SUBCOMMANDS]


def strip_wrappers(command: str) -> str:
    """Strip wrapper commands (timeout, nice, env, etc.) from command.

    Returns the inner command after stripping wrappers.
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return command

    i = 0
    while i < len(tokens):
        base_cmd = tokens[i].split("/")[-1]  # Handle /usr/bin/timeout etc.

        if base_cmd == "timeout":
            i += 1
            # Skip flags
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
            # Skip duration
            if i < len(tokens):
                i += 1
        elif base_cmd == "nice":
            i += 1
            while i < len(tokens) and (tokens[i].startswith("-") or tokens[i].isdigit()):
                i += 1
        elif base_cmd in ("nohup", "time"):
            i += 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
        elif base_cmd == "stdbuf":
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
                if i < len(tokens) and not tokens[i].startswith("-"):
                    i += 1  # Skip value
        elif base_cmd == "env":
            i += 1
            # Skip VAR=val pairs and flags
            while i < len(tokens):
                if "=" in tokens[i]:
                    i += 1
                elif tokens[i].startswith("-"):
                    i += 1
                else:
                    break
        elif base_cmd in ("sudo", "doas"):
            i += 1
            while i < len(tokens) and tokens[i].startswith("-"):
                i += 1
        else:
            break

    if i >= len(tokens):
        return command

    return " ".join(tokens[i:])


def get_base_command(command: str) -> str:
    """Extract the base command name from a command string."""
    stripped = strip_wrappers(command.strip())
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()

    if not tokens:
        return ""

    # Handle path prefix: /usr/bin/git → git
    return tokens[0].split("/")[-1]


# ---------------------------------------------------------------------------
# Read-only classification
# ---------------------------------------------------------------------------


def is_read_only_command(command: str) -> bool:
    """Check if a command is read-only (safe to auto-allow).

    Handles compound commands — ALL subcommands must be read-only.
    """
    subcommands = split_compound_command(command)

    if len(subcommands) > MAX_SUBCOMMANDS:
        return False  # Too complex to analyze

    for subcmd in subcommands:
        base = get_base_command(subcmd)
        if not base:
            continue

        # Check redirections — any > or >> makes it a write
        if re.search(r"(?<![12])>|>>", subcmd):
            return False

        if base == "git":
            # Check git subcommand
            try:
                tokens = shlex.split(strip_wrappers(subcmd))
            except ValueError:
                return False
            git_subcmd = None
            for t in tokens[1:]:
                if not t.startswith("-"):
                    git_subcmd = t
                    break
            if git_subcmd and git_subcmd in GIT_WRITE_SUBCOMMANDS:
                return False
            continue

        if base in WRITE_COMMANDS:
            return False

        if base not in READ_ONLY_COMMANDS:
            # Unknown command — not safe to assume read-only
            # But common dev commands that run things (pytest, make, etc.) are writes
            return False

    return True


# ---------------------------------------------------------------------------
# Path extraction
# ---------------------------------------------------------------------------


def extract_paths_from_command(command: str) -> list[str]:
    """Extract file paths from a command for permission checking.

    Returns paths that the command will read from or write to.
    """
    paths: list[str] = []
    stripped = strip_wrappers(command.strip())

    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return paths

    if not tokens:
        return paths

    base = tokens[0].split("/")[-1]

    # For rm/rmdir, all non-flag args are targets
    if base in ("rm", "rmdir"):
        after_opts = False
        for t in tokens[1:]:
            if t == "--":
                after_opts = True
                continue
            if after_opts or not t.startswith("-"):
                paths.append(t)

    # For file read commands
    elif base in ("cat", "head", "tail", "less", "more", "wc", "stat", "file"):
        for t in tokens[1:]:
            if not t.startswith("-"):
                paths.append(t)

    # For cp/mv: last arg is destination
    elif base in ("cp", "mv"):
        non_flags = [t for t in tokens[1:] if not t.startswith("-")]
        paths.extend(non_flags)

    # For mkdir/touch: all non-flag args
    elif base in ("mkdir", "touch"):
        for t in tokens[1:]:
            if not t.startswith("-"):
                paths.append(t)

    # For sed with -i (in-place edit)
    elif base == "sed":
        if "-i" in tokens:
            # In-place edit — find file args
            non_flags = [t for t in tokens[1:] if not t.startswith("-") and not t.startswith("s/")]
            paths.extend(non_flags)

    # For redirections: extract target file
    redirect_match = re.search(r"(?:>>?)\s*(\S+)", command)
    if redirect_match:
        paths.append(redirect_match.group(1))

    return paths


# ---------------------------------------------------------------------------
# Bash permission check
# ---------------------------------------------------------------------------


def check_bash_permission(
    command: str,
    context: PermissionContext,
) -> PermissionResult:
    """Check permission for a bash command.

    Returns a PermissionResult indicating whether the command can proceed.
    """
    if not command.strip():
        return PermissionResult(behavior=PermissionBehavior.ALLOW)

    subcommands = split_compound_command(command)

    if len(subcommands) > MAX_SUBCOMMANDS:
        return PermissionResult(
            behavior=PermissionBehavior.ASK,
            reason=f"Command too complex ({len(subcommands)} subcommands) — requires approval",
        )

    # Check each subcommand
    for subcmd in subcommands:
        base = get_base_command(subcmd)
        if not base:
            continue

        # Check for dangerous removals
        if base in ("rm", "rmdir"):
            paths = extract_paths_from_command(subcmd)
            for path in paths:
                if is_dangerous_removal_target(path):
                    return PermissionResult(
                        behavior=PermissionBehavior.DENY,
                        reason=f"Dangerous removal target: {path}",
                        safety_check=True,
                    )

        # Check all extracted paths
        paths = extract_paths_from_command(subcmd)
        for path in paths:
            if is_dangerous_file(path):
                return PermissionResult(
                    behavior=PermissionBehavior.ASK,
                    reason=f"Accesses dangerous file: {path}",
                    safety_check=True,
                )

    # Read-only commands in cwd → auto-allow
    if is_read_only_command(command):
        return PermissionResult(
            behavior=PermissionBehavior.ALLOW,
            reason="Read-only command",
        )

    # Write commands in cwd with accept_edits → allow
    if context.mode == PermissionContext.mode:
        pass  # handled by caller

    # Default: needs approval
    return PermissionResult(
        behavior=PermissionBehavior.ASK,
        reason="Write command — requires approval",
    )
