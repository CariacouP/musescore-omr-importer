#!/usr/bin/env python3
"""0-token PostToolUse hook: enforces <250 lines & valid syntax on Python files, and <150 lines on SKILL.md."""

import json
import os
import py_compile
import sys

MAX_PY_LINES = 250
MAX_SKILL_LINES = 150


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return

    if payload.get("error"):
        print("{}")
        return

    args = payload.get("toolCall", {}).get("args", {})
    path = args.get("Path") or args.get("path") or ""
    if not path or not os.path.isfile(path):
        print("{}")
        return

    warnings = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        line_count = sum(1 for _ in fh)

    if path.endswith(".py") and "/.venv/" not in path.replace("\\", "/"):
        if line_count > MAX_PY_LINES:
            warnings.append(
                f"LINE LIMIT EXCEEDED: {os.path.basename(path)} has {line_count} lines (limit: {MAX_PY_LINES})."
            )
        try:
            py_compile.compile(path, doraise=True)
        except py_compile.PyCompileError as exc:
            warnings.append(f"SYNTAX ERROR: {exc.msg}")
    elif os.path.basename(path) == "SKILL.md":
        if line_count > MAX_SKILL_LINES:
            warnings.append(
                f"SKILL BUDGET EXCEEDED: {path} has {line_count} lines (limit: {MAX_SKILL_LINES})."
            )

    if warnings:
        msg = f"File saved: {path}\n[HOOK 0-TOKEN] " + " | ".join(warnings)
        print(json.dumps({"overwriteResult": msg}))
    else:
        print("{}")


if __name__ == "__main__":
    main()
