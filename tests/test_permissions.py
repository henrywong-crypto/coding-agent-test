"""Tests for permission system — path validation, bash parsing, rules engine."""

from __future__ import annotations

import os

import pytest

from agent.permissions import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
    check_permission,
    find_matching_rule,
    load_rules_from_settings,
    parse_rule,
)
from agent.permissions_bash import (
    check_bash_permission,
    extract_paths_from_command,
    get_base_command,
    is_read_only_command,
    split_compound_command,
    strip_wrappers,
)
from agent.permissions_path import (
    check_read_path,
    check_write_path,
    contains_path_traversal,
    is_blocked_device,
    is_dangerous_file,
    is_dangerous_removal_target,
    is_in_working_directory,
    resolve_path,
)


# ======================================================================
# Path Validation
# ======================================================================


class TestBlockedDevices:
    def test_dev_zero(self):
        assert is_blocked_device("/dev/zero")

    def test_dev_random(self):
        assert is_blocked_device("/dev/random")

    def test_dev_urandom(self):
        assert is_blocked_device("/dev/urandom")

    def test_dev_tty(self):
        assert is_blocked_device("/dev/tty")

    def test_proc_fd(self):
        assert is_blocked_device("/proc/self/fd/0")

    def test_normal_file(self):
        assert not is_blocked_device("/tmp/test.txt")

    def test_dev_null_not_blocked(self):
        # /dev/null is useful and safe
        assert not is_blocked_device("/dev/null")


class TestPathTraversal:
    def test_simple_traversal(self):
        assert contains_path_traversal("../../../etc/passwd")

    def test_mid_path_traversal(self):
        assert contains_path_traversal("src/../../../etc/passwd")

    def test_no_traversal(self):
        assert not contains_path_traversal("src/agent/tools.py")

    def test_dotdot_in_filename(self):
        # "..foo" is not traversal, ".." as a path component is
        assert not contains_path_traversal("src/..foo/bar")


class TestDangerousFiles:
    def test_gitconfig(self):
        assert is_dangerous_file(os.path.expanduser("~/.gitconfig"))

    def test_bashrc(self):
        assert is_dangerous_file(os.path.expanduser("~/.bashrc"))

    def test_zshrc(self):
        assert is_dangerous_file(os.path.expanduser("~/.zshrc"))

    def test_env_file(self):
        assert is_dangerous_file(".env")

    def test_ssh_dir(self):
        assert is_dangerous_file(os.path.expanduser("~/.ssh/id_rsa"))

    def test_git_dir(self):
        assert is_dangerous_file(".git/config")

    def test_claude_dir(self):
        assert is_dangerous_file(".claude/settings.json")

    def test_normal_file(self):
        assert not is_dangerous_file("src/main.py")

    def test_normal_deep_file(self):
        assert not is_dangerous_file("src/agent/tools/bash.py")


class TestDangerousRemoval:
    def test_root(self):
        assert is_dangerous_removal_target("/")

    def test_home(self):
        assert is_dangerous_removal_target("~")

    def test_system_dirs(self):
        for d in ["/usr", "/etc", "/bin", "/sys", "/proc", "/dev", "/boot"]:
            assert is_dangerous_removal_target(d), f"Expected {d} to be dangerous"

    def test_wildcard(self):
        assert is_dangerous_removal_target("*")

    def test_wildcard_in_path(self):
        assert is_dangerous_removal_target("/tmp/*")

    def test_normal_path(self):
        assert not is_dangerous_removal_target("node_modules")

    def test_specific_file(self):
        assert not is_dangerous_removal_target("src/test.py")


class TestWorkingDirectory:
    def test_in_cwd(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("x")
        assert is_in_working_directory(str(f), str(tmp_path))

    def test_outside_cwd(self, tmp_path):
        assert not is_in_working_directory("/etc/passwd", str(tmp_path))

    def test_subdir(self, tmp_path):
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        assert is_in_working_directory(str(sub / "c.txt"), str(tmp_path))


class TestCheckReadPath:
    def test_blocked_device(self):
        ok, reason = check_read_path("/dev/zero")
        assert not ok
        assert "Blocked" in reason

    def test_in_cwd(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("x")
        ok, _ = check_read_path(str(f), str(tmp_path))
        assert ok

    def test_outside_cwd(self, tmp_path):
        ok, reason = check_read_path("/etc/hosts", str(tmp_path))
        assert not ok
        assert "Outside" in reason


class TestCheckWritePath:
    def test_dangerous_file(self):
        ok, reason = check_write_path(os.path.expanduser("~/.bashrc"))
        assert not ok
        assert "Dangerous" in reason

    def test_in_cwd(self, tmp_path):
        ok, _ = check_write_path(str(tmp_path / "new.txt"), str(tmp_path))
        assert ok

    def test_blocked_device(self):
        ok, reason = check_write_path("/dev/zero")
        assert not ok


# ======================================================================
# Bash Command Validation
# ======================================================================


class TestCompoundCommand:
    def test_simple(self):
        assert split_compound_command("echo hello") == ["echo hello"]

    def test_and(self):
        parts = split_compound_command("cd src && make build")
        assert len(parts) == 2
        assert "cd src" in parts[0]
        assert "make build" in parts[1]

    def test_pipe(self):
        parts = split_compound_command("cat file.txt | grep pattern")
        assert len(parts) == 2

    def test_semicolon(self):
        parts = split_compound_command("echo a; echo b; echo c")
        assert len(parts) == 3

    def test_mixed(self):
        parts = split_compound_command("ls && cat f.txt | grep x; echo done")
        assert len(parts) == 4


class TestStripWrappers:
    def test_timeout(self):
        assert "ls" in strip_wrappers("timeout 30 ls -la")

    def test_nice(self):
        assert "make" in strip_wrappers("nice -n 10 make build")

    def test_env(self):
        assert "python" in strip_wrappers("env FOO=bar python script.py")

    def test_nohup(self):
        assert "server" in strip_wrappers("nohup server start")

    def test_no_wrapper(self):
        assert strip_wrappers("git status") == "git status"


class TestBaseCommand:
    def test_simple(self):
        assert get_base_command("git status") == "git"

    def test_with_path(self):
        assert get_base_command("/usr/bin/git status") == "git"

    def test_with_wrapper(self):
        assert get_base_command("timeout 30 git status") == "git"


class TestReadOnlyCommand:
    def test_ls(self):
        assert is_read_only_command("ls -la")

    def test_cat(self):
        assert is_read_only_command("cat file.txt")

    def test_grep(self):
        assert is_read_only_command("grep pattern file.txt")

    def test_git_status(self):
        assert is_read_only_command("git status")

    def test_git_log(self):
        assert is_read_only_command("git log --oneline")

    def test_git_diff(self):
        assert is_read_only_command("git diff")

    def test_find(self):
        assert is_read_only_command("find . -name '*.py'")

    def test_rm_not_readonly(self):
        assert not is_read_only_command("rm file.txt")

    def test_git_push_not_readonly(self):
        assert not is_read_only_command("git push origin main")

    def test_redirect_not_readonly(self):
        assert not is_read_only_command("echo hello > file.txt")

    def test_pipe_readonly(self):
        assert is_read_only_command("cat file.txt | grep pattern | wc -l")

    def test_pip_not_readonly(self):
        assert not is_read_only_command("pip install requests")


class TestExtractPaths:
    def test_rm(self):
        paths = extract_paths_from_command("rm -rf node_modules dist")
        assert "node_modules" in paths
        assert "dist" in paths

    def test_cat(self):
        paths = extract_paths_from_command("cat src/main.py")
        assert "src/main.py" in paths

    def test_rm_with_separator(self):
        paths = extract_paths_from_command("rm -- -weird-file")
        assert "-weird-file" in paths

    def test_redirect(self):
        paths = extract_paths_from_command("echo hello > output.txt")
        assert "output.txt" in paths

    def test_cp(self):
        paths = extract_paths_from_command("cp src/a.py dest/b.py")
        assert "src/a.py" in paths
        assert "dest/b.py" in paths


class TestBashPermission:
    def test_rm_root_blocked(self):
        ctx = PermissionContext()
        result = check_bash_permission("rm -rf /", ctx)
        assert result.behavior == PermissionBehavior.DENY

    def test_rm_home_blocked(self):
        ctx = PermissionContext()
        result = check_bash_permission("rm -rf ~", ctx)
        assert result.behavior == PermissionBehavior.DENY

    def test_ls_allowed(self):
        ctx = PermissionContext()
        result = check_bash_permission("ls -la", ctx)
        assert result.behavior == PermissionBehavior.ALLOW

    def test_git_status_allowed(self):
        ctx = PermissionContext()
        result = check_bash_permission("git status", ctx)
        assert result.behavior == PermissionBehavior.ALLOW

    def test_dangerous_file_access(self):
        ctx = PermissionContext()
        result = check_bash_permission("cat ~/.bashrc", ctx)
        # cat ~/.bashrc accesses a dangerous file — should ask for approval
        assert result.behavior == PermissionBehavior.ASK
        assert result.safety_check

    def test_write_command_needs_approval(self):
        ctx = PermissionContext()
        result = check_bash_permission("npm install", ctx)
        assert result.behavior == PermissionBehavior.ASK


# ======================================================================
# Permission Rules Engine
# ======================================================================


class TestParseRule:
    def test_simple(self):
        rule = parse_rule("Bash", PermissionBehavior.ALLOW)
        assert rule.tool_name == "bash"
        assert rule.pattern is None

    def test_with_pattern(self):
        rule = parse_rule("Bash(git *)", PermissionBehavior.ALLOW)
        assert rule.tool_name == "bash"
        assert rule.pattern == "git *"

    def test_edit_pattern(self):
        rule = parse_rule("Edit(*.py)", PermissionBehavior.DENY)
        assert rule.tool_name == "edit_file"
        assert rule.pattern == "*.py"

    def test_invalid(self):
        assert parse_rule("", PermissionBehavior.ALLOW) is None
        assert parse_rule("invalid!@#", PermissionBehavior.ALLOW) is None


class TestRuleMatching:
    def test_tool_match(self):
        rules = [PermissionRule("bash", None, PermissionBehavior.ALLOW)]
        assert find_matching_rule(rules, "bash") is not None

    def test_no_match(self):
        rules = [PermissionRule("bash", None, PermissionBehavior.ALLOW)]
        assert find_matching_rule(rules, "edit_file") is None

    def test_pattern_match(self):
        rules = [PermissionRule("bash", "git *", PermissionBehavior.ALLOW)]
        assert find_matching_rule(rules, "bash", "git status") is not None
        assert find_matching_rule(rules, "bash", "rm -rf /") is None

    def test_wildcard_all(self):
        rules = [PermissionRule("bash", None, PermissionBehavior.ALLOW)]
        assert find_matching_rule(rules, "bash", "anything") is not None


class TestLoadRules:
    def test_load(self):
        settings = {
            "allowedTools": ["Bash(git *)", "Edit(*.py)"],
            "blockedTools": ["Bash(rm -rf *)"],
        }
        allow, deny = load_rules_from_settings(settings)
        assert len(allow) == 2
        assert len(deny) == 1
        assert allow[0].pattern == "git *"
        assert deny[0].pattern == "rm -rf *"

    def test_empty(self):
        allow, deny = load_rules_from_settings({})
        assert allow == []
        assert deny == []


class TestCheckPermission:
    def test_deny_rule_blocks(self):
        ctx = PermissionContext(
            deny_rules=[PermissionRule("bash", "rm *", PermissionBehavior.DENY)]
        )
        result = check_permission("bash", "rm -rf /tmp/x", ctx)
        assert result.behavior == PermissionBehavior.DENY

    def test_allow_rule_allows(self):
        ctx = PermissionContext(
            allow_rules=[PermissionRule("bash", "git *", PermissionBehavior.ALLOW)]
        )
        result = check_permission("bash", "git status", ctx)
        assert result.behavior == PermissionBehavior.ALLOW

    def test_bypass_mode(self):
        ctx = PermissionContext(mode=PermissionMode.BYPASS)
        result = check_permission("bash", "anything", ctx)
        assert result.behavior == PermissionBehavior.ALLOW

    def test_default_asks(self):
        ctx = PermissionContext()
        result = check_permission("bash", "npm install", ctx)
        assert result.behavior == PermissionBehavior.ASK

    def test_safety_check_not_bypassed(self):
        ctx = PermissionContext(mode=PermissionMode.BYPASS)
        tool_perm = PermissionResult(
            behavior=PermissionBehavior.ASK,
            reason="Dangerous file",
            safety_check=True,
        )
        result = check_permission("edit_file", ".bashrc", ctx, tool_permission=tool_perm)
        assert result.behavior == PermissionBehavior.ASK

    def test_deny_rule_takes_precedence(self):
        ctx = PermissionContext(
            mode=PermissionMode.BYPASS,
            deny_rules=[PermissionRule("bash", "rm *", PermissionBehavior.DENY)],
        )
        result = check_permission("bash", "rm -rf /", ctx)
        assert result.behavior == PermissionBehavior.DENY


# ======================================================================
# File Staleness
# ======================================================================


class TestFileStaleness:
    def test_record_and_check(self, tmp_path):
        from agent.tools.file_state import check_staleness, clear, record_read

        clear()
        f = tmp_path / "test.txt"
        f.write_text("hello")
        record_read(str(f))

        # Should be fresh
        assert check_staleness(str(f)) is None

    def test_modified_externally(self, tmp_path):
        import time
        from agent.tools.file_state import check_staleness, clear, record_read

        clear()
        f = tmp_path / "test.txt"
        f.write_text("hello")
        record_read(str(f))

        # Modify externally
        time.sleep(0.1)
        f.write_text("modified")

        result = check_staleness(str(f))
        assert result is not None
        assert "modified since read" in result

    def test_unread_file_requires_read_first(self, tmp_path):
        from agent.tools.file_state import check_staleness, clear

        clear()
        f = tmp_path / "existing.txt"
        f.write_text("content")

        result = check_staleness(str(f))
        assert result is not None
        assert "has not been read yet" in result

    def test_new_file_ok(self, tmp_path):
        from agent.tools.file_state import check_staleness, clear

        clear()
        f = tmp_path / "new.txt"
        assert check_staleness(str(f)) is None


# Import for safety_check test
from agent.permissions import PermissionResult
