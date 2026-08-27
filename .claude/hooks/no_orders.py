#!/usr/bin/env python3
"""
Read-only guard for the Dashbordz project.

This script is run in three modes:

  --pre      PreToolUse hook (via stdin JSON).  Blocks Write/Edit/MultiEdit/
             NotebookEdit calls whose content would introduce order-placement
             API calls.  Also blocks path-traversal and writes to sensitive
             files.

  --scan     PostToolUse / Stop hook.  Walks src/, config/, tests/,
             notebooks/ and reports any order-API symbols found.  Exits 0
             unless --strict is also given.

  --staged   git pre-commit hook.  Reads `git diff --cached -U0` and
             checks only the *added* lines for order-API symbols.
             Exits 1 if any are found.

All modes share the same blocklist.  A line containing the literal text
  # readonly-guard: allow
is exempt from all checks.  Use this sparingly — it exists only for the
files that legitimately reference the blocklist itself (e.g. _backend.py's
whitelist declaration, ReadOnlyIB's _FORBIDDEN set, and this file).

The script is written in pure stdlib Python and requires no dependencies
beyond what ships with Python 3.11+.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# ── Blocklist ─────────────────────────────────────────────────────────────────
# Symbols whose presence in *source code* indicates an order-placement or
# account-modification API call.  Each is anchored with \b so "openOrders" is
# not caught by "Order".
_BLOCKLIST_PATTERNS: list[str] = [  # readonly-guard: allow
    r"\bplaceOrder\b",
    r"\bplaceOrderAsync\b",
    r"\bcancelOrder\b",
    r"\bcancelOrderAsync\b",
    r"\breqGlobalCancel\b",
    r"\bwhatIfOrder\b",
    r"\bwhatIfOrderAsync\b",
    r"\bexerciseOptions\b",
    r"\bOrder\s*\(",
    r"\bMarketOrder\b",
    r"\bLimitOrder\b",
    r"\bStopOrder\b",
    r"\bStopLimitOrder\b",
    r"\bTrailStopOrder\b",
    r"\bbracketOrder\b",
    r"\boneCancelsAll\b",
    r"\btransmit\s*=\s*True\b",
    r"from\s+ib_(?:async|insync)\s+import\s+.*Order",
    r"\breqIds\b",
]

_COMPILED = [re.compile(p) for p in _BLOCKLIST_PATTERNS]

# Files that are allowed to contain these patterns by design.
_EXEMPT_FILES = {
    "no_orders.py",          # this file
    "_backend.py",           # the single import point (re-exports whitelist only)
    "connection.py",         # ReadOnlyIB._FORBIDDEN set
    "test_readonly_guard.py",# tests that exercise the guard itself
}

# Directories to scan in --scan / --staged modes.
_SCAN_DIRS = ["src", "config", "tests", "notebooks"]

# ── Escape hatch ──────────────────────────────────────────────────────────────
_ESCAPE = "# readonly-guard: allow"


def _is_exempt(line: str) -> bool:
    return _ESCAPE in line


def _check_text(text: str, source: str = "<text>") -> list[tuple[int, str, str]]:
    """Return (line_no, pattern_str, line_text) for each violation.

    Lines containing the escape hatch are skipped.
    """
    violations: list[tuple[int, str, str]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if _is_exempt(raw_line):
            continue
        for pat, compiled in zip(_BLOCKLIST_PATTERNS, _COMPILED):
            if compiled.search(raw_line):
                violations.append((lineno, pat, raw_line.rstrip()))
    return violations


def _check_file_with_ast(path: Path) -> list[tuple[int, str, str]]:
    """Parse the file with ast and check attribute/name nodes.

    This avoids false positives on string literals and comments
    while still catching raw-text patterns via a second regex pass.
    """
    violations: list[tuple[int, str, str]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # Regex pass first (catches getattr-style evasion, string construction, etc.)
    violations.extend(_check_text(text, str(path)))

    # AST pass (catches direct references the regex may have annotated on a
    # comment line that the regex picked up unnecessarily — the AST pass
    # de-duplicates on line number and gives a second opinion)
    try:
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", None)
            if lineno is None:
                continue
            if isinstance(node, (ast.Attribute, ast.Name)):
                name = node.attr if isinstance(node, ast.Attribute) else node.id
                for pat, compiled in zip(_BLOCKLIST_PATTERNS, _COMPILED):
                    if compiled.search(name):
                        raw = lines[lineno - 1] if lineno <= len(lines) else ""
                        if not _is_exempt(raw):
                            # Record as a unique finding (regex may have it too)
                            violations.append((lineno, pat, raw.rstrip()))
    except SyntaxError:
        pass  # Keep the regex-only results

    # Deduplicate by (lineno, pattern)
    seen: set[tuple[int, str]] = set()
    deduped: list[tuple[int, str, str]] = []
    for lineno, pat, line in violations:
        key = (lineno, pat)
        if key not in seen:
            seen.add(key)
            deduped.append((lineno, pat, line))
    return sorted(deduped)


# ── Mode: --pre ───────────────────────────────────────────────────────────────


def _deny(reason: str) -> None:
    """Print a Claude Code PreToolUse deny decision and exit 2."""
    decision = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    print(json.dumps(decision), flush=True)
    print(f"[no_orders] BLOCKED: {reason}", file=sys.stderr, flush=True)
    sys.exit(2)


def run_pre() -> None:
    """Handle a PreToolUse hook call.  Reads JSON from stdin."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        sys.exit(0)  # Malformed input — let it through rather than brick the session

    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})

    # ── Path safety ──────────────────────────────────────────────────────────
    file_path_raw = tool_input.get("file_path") or tool_input.get("path") or ""
    if file_path_raw:
        try:
            file_path = Path(file_path_raw).resolve()
            project_dir = Path(
                os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd().resolve())
            ).resolve()
            # Deny writes outside the project directory
            file_path.relative_to(project_dir)  # raises ValueError if outside
        except ValueError:
            _deny(
                f"Path traversal denied: {file_path_raw!r} is outside the project directory."
            )
        # Deny writes to sensitive files
        sensitive = [".env", ".env.*", "*.parquet"]
        for pat in sensitive:
            if Path(file_path_raw).match(pat):
                _deny(f"Write to sensitive file {file_path_raw!r} is not permitted.")

    # ── Content check ────────────────────────────────────────────────────────
    # Collect all candidate text from the tool input
    texts: list[str] = []
    if tool_name in ("Write", "NotebookEdit"):
        content = tool_input.get("content") or tool_input.get("new_source") or ""
        texts.append(content)
    elif tool_name == "Edit":
        texts.append(tool_input.get("new_string", ""))
    elif tool_name == "MultiEdit":
        for edit in tool_input.get("edits", []):
            texts.append(edit.get("new_string", ""))

    for text in texts:
        violations = _check_text(text)
        if violations:
            lineno, pat, line_txt = violations[0]
            fname = Path(file_path_raw).name if file_path_raw else "<unknown>"
            _deny(
                f"Order-placement API detected in {fname}:{lineno} — "
                f"matched pattern {pat!r}: {line_txt!r}. "
                "Dashbordz is a read-only analysis tool and must never place orders."
            )

    sys.exit(0)  # Allow


# ── Mode: --scan ──────────────────────────────────────────────────────────────


def run_scan(strict: bool = False) -> None:
    """Walk source directories and report any order-API symbols."""
    project_dir = Path(
        os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd())
    ).resolve()

    all_violations: list[tuple[Path, int, str, str]] = []

    for scan_dir in _SCAN_DIRS:
        d = project_dir / scan_dir
        if not d.exists():
            continue
        for py_file in sorted(d.rglob("*.py")):
            if py_file.name in _EXEMPT_FILES:
                continue
            try:
                viols = _check_file_with_ast(py_file)
                for lineno, pat, line in viols:
                    all_violations.append((py_file, lineno, pat, line))
            except Exception:
                pass

    if all_violations:
        print(
            f"[no_orders] VIOLATIONS ({len(all_violations)} found):",
            file=sys.stderr,
        )
        for path, lineno, pat, line in all_violations:
            rel = path.relative_to(project_dir)
            print(f"  {rel}:{lineno}  [{pat}]  {line}", file=sys.stderr)
        if strict:
            sys.exit(2)
    # Scan mode exits 0 even if violations are found (unless --strict).
    sys.exit(0)


# ── Mode: --staged ────────────────────────────────────────────────────────────


def run_staged() -> None:
    """Parse `git diff --cached -U0` and check only added lines."""
    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "-U0"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        print(f"[no_orders] git diff failed: {exc}", file=sys.stderr)
        sys.exit(0)  # Don't block commits if git diff fails

    diff_text = result.stdout
    current_file = "<unknown>"
    violations: list[tuple[str, int, str, str]] = []
    line_offset = 0

    for diff_line in diff_text.splitlines():
        if diff_line.startswith("+++ "):
            # "b/path/to/file.py" — strip the "b/" prefix
            current_file = diff_line[4:].lstrip("b/").lstrip("/")
        elif diff_line.startswith("@@ "):
            # @@ -old_start,old_count +new_start,new_count @@
            m = re.search(r"\+(\d+)", diff_line)
            line_offset = int(m.group(1)) - 1 if m else 0
        elif diff_line.startswith("+") and not diff_line.startswith("+++"):
            added_line = diff_line[1:]  # Strip the leading "+"
            if _is_exempt(added_line):
                continue
            if Path(current_file).name in _EXEMPT_FILES:
                continue
            for pat, compiled in zip(_BLOCKLIST_PATTERNS, _COMPILED):
                if compiled.search(added_line):
                    violations.append(
                        (current_file, line_offset, pat, added_line.rstrip())
                    )
            line_offset += 1
        elif not diff_line.startswith("-"):
            line_offset += 1

    if violations:
        print(
            "[no_orders] COMMIT BLOCKED — order-placement API detected in staged changes:",
            file=sys.stderr,
        )
        for fname, lineno, pat, line in violations:
            print(f"  {fname}:{lineno}  [{pat}]  {line}", file=sys.stderr)
        print(
            "\nDashbordz is a read-only analysis tool. Remove any order-placement calls before committing.",
            file=sys.stderr,
        )
        sys.exit(1)

    sys.exit(0)


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    args = sys.argv[1:]

    # Log internal errors but never let them block the session
    log_path = Path(__file__).parent / "no_orders.log"
    try:
        if "--pre" in args:
            run_pre()
        elif "--staged" in args:
            run_staged()
        elif "--scan" in args:
            run_scan(strict="--strict" in args)
        else:
            # Default: scan without strict mode
            run_scan(strict=False)
    except SystemExit:
        raise
    except Exception as exc:
        try:
            with log_path.open("a", encoding="utf-8") as f:
                import traceback

                f.write(f"\n--- no_orders.py error ---\n{traceback.format_exc()}\n")
        except Exception:
            pass
        sys.exit(0)  # Never brick the session


if __name__ == "__main__":
    main()
