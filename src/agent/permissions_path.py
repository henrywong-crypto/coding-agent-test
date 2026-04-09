"""Path validation for permission system.

Matches Claude Code's filesystem.ts security checks:
  - Dangerous files/directories (dotfiles, config files)
  - Blocked device paths (/dev/zero, /dev/random, etc.)
  - Symlink resolution
  - Path traversal detection
  - Working directory scope checking
  - Case-insensitive normalization (macOS/Windows)
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants matching Claude Code filesystem.ts
# ---------------------------------------------------------------------------

DANGEROUS_FILES: frozenset[str] = frozenset({
    ".gitconfig",
    ".gitmodules",
    ".bashrc",
    ".bash_profile",
    ".zshrc",
    ".zprofile",
    ".profile",
    ".ripgreprc",
    ".mcp.json",
    ".claude.json",
    ".env",
    ".env.local",
    ".env.production",
    ".npmrc",
    ".pypirc",
    "credentials.json",
    "credentials",
})

DANGEROUS_DIRECTORIES: frozenset[str] = frozenset({
    ".git",
    ".vscode",
    ".idea",
    ".claude",
    ".ssh",
    ".gnupg",
    ".aws",
})

BLOCKED_DEVICE_PATHS: frozenset[str] = frozenset({
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/stdin",
    "/dev/tty",
    "/dev/stdout",
    "/dev/stderr",
    "/proc/self/fd/0",
    "/proc/self/fd/1",
    "/proc/self/fd/2",
})

# Paths that should never be targets of rm/rmdir
DANGEROUS_REMOVAL_PATHS: frozenset[str] = frozenset({
    "*",
    "/",
    "~",
    os.path.expanduser("~"),
    "/usr",
    "/tmp",
    "/etc",
    "/bin",
    "/sbin",
    "/lib",
    "/sys",
    "/proc",
    "/dev",
    "/boot",
    "/root",
    "/var",
    "/opt",
    "/home",
})

# Case-insensitive filesystem?
_CASE_INSENSITIVE = platform.system() in ("Darwin", "Windows")


# ---------------------------------------------------------------------------
# Path normalization
# ---------------------------------------------------------------------------


def normalize_for_comparison(path: str) -> str:
    """Normalize a path for security comparison.

    - Resolves symlinks
    - Normalizes case on case-insensitive filesystems (macOS, Windows)
    - Removes trailing slashes
    """
    normalized = os.path.normpath(path)
    if _CASE_INSENSITIVE:
        normalized = normalized.lower()
    return normalized


def resolve_path(path: str) -> str:
    """Resolve a path: expand ~, make absolute, resolve symlinks."""
    expanded = os.path.expanduser(path)
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.getcwd(), expanded)
    # Resolve symlinks
    try:
        resolved = str(Path(expanded).resolve())
    except (OSError, ValueError):
        resolved = os.path.normpath(expanded)
    return resolved


# ---------------------------------------------------------------------------
# Path checks
# ---------------------------------------------------------------------------


def is_blocked_device(path: str) -> bool:
    """Check if path is a blocked device file."""
    normalized = normalize_for_comparison(path)
    return normalized in BLOCKED_DEVICE_PATHS


def contains_path_traversal(path: str) -> bool:
    """Check if path contains directory traversal sequences."""
    parts = path.replace("\\", "/").split("/")
    return ".." in parts


def is_in_working_directory(path: str, working_dir: str | None = None) -> bool:
    """Check if a path is within the working directory.

    Resolves symlinks before checking to prevent bypass via symlink.
    """
    if not path:
        return False

    cwd = working_dir or os.getcwd()
    resolved = resolve_path(path)
    resolved_cwd = resolve_path(cwd)

    norm_path = normalize_for_comparison(resolved)
    norm_cwd = normalize_for_comparison(resolved_cwd)

    # Path must be under or equal to cwd
    return norm_path == norm_cwd or norm_path.startswith(norm_cwd + os.sep)


def is_dangerous_file(path: str) -> bool:
    """Check if path targets a dangerous file (dotfiles, config, credentials).

    Checks both the filename and any parent directory components.
    Works with both existing and non-existing paths.
    """
    # Normalize without requiring file to exist
    expanded = os.path.expanduser(path)
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.getcwd(), expanded)
    normalized = os.path.normpath(expanded)

    parts = normalized.replace("\\", "/").split("/")
    basename = parts[-1] if parts else ""

    # Check filename
    check_name = basename.lower() if _CASE_INSENSITIVE else basename
    dangerous_files = {f.lower() for f in DANGEROUS_FILES} if _CASE_INSENSITIVE else DANGEROUS_FILES
    if check_name in dangerous_files:
        return True

    # Check if any parent directory is dangerous
    dangerous_dirs = {d.lower() for d in DANGEROUS_DIRECTORIES} if _CASE_INSENSITIVE else DANGEROUS_DIRECTORIES
    for part in parts:
        check_part = part.lower() if _CASE_INSENSITIVE else part
        if check_part in dangerous_dirs:
            return True

    return False


def is_dangerous_removal_target(path: str) -> bool:
    """Check if a path is too dangerous to rm/rmdir.

    Prevents accidental deletion of system directories, home, root, etc.
    """
    if not path:
        return True

    resolved = resolve_path(path)
    normalized = normalize_for_comparison(resolved)

    # Check exact matches
    for dangerous in DANGEROUS_REMOVAL_PATHS:
        dangerous_norm = normalize_for_comparison(resolve_path(dangerous)) if dangerous not in ("*", "~") else dangerous
        if dangerous == "*":
            if path.strip() == "*":
                return True
        elif normalized == dangerous_norm:
            return True

    # Wildcard at end: path/*
    if path.rstrip().endswith("/*") or path.rstrip().endswith("\\*"):
        parent = path.rstrip()[:-2]
        return is_dangerous_removal_target(parent)

    return False


# ---------------------------------------------------------------------------
# Permission checks for file operations
# ---------------------------------------------------------------------------


def check_read_path(path: str, working_dir: str | None = None) -> tuple[bool, str]:
    """Validate a path for read access.

    Returns (is_allowed, reason).
    - Blocked devices always denied
    - Paths in cwd allowed
    - Paths outside cwd need approval
    """
    if is_blocked_device(path):
        return False, f"Blocked device: {path}"

    resolved = resolve_path(path)
    if is_blocked_device(resolved):
        return False, f"Blocked device (resolved): {resolved}"

    if contains_path_traversal(path):
        # Path traversal in the raw input is suspicious, but resolve and check
        if not is_in_working_directory(path, working_dir):
            return False, f"Path traversal outside working directory"

    if is_in_working_directory(path, working_dir):
        return True, "In working directory"

    return False, "Outside working directory — needs approval"


def check_write_path(path: str, working_dir: str | None = None) -> tuple[bool, str]:
    """Validate a path for write access.

    Returns (is_allowed, reason).
    Safety checks are always enforced (bypass-immune).
    """
    if is_blocked_device(path):
        return False, f"Blocked device: {path}"

    resolved = resolve_path(path)
    if is_blocked_device(resolved):
        return False, f"Blocked device (resolved): {resolved}"

    if is_dangerous_file(path):
        return False, f"Dangerous file: {path} — cannot auto-edit config/dotfiles"

    if contains_path_traversal(path):
        if not is_in_working_directory(path, working_dir):
            return False, "Path traversal outside working directory"

    if is_in_working_directory(path, working_dir):
        return True, "In working directory"

    return False, "Outside working directory — needs approval"
