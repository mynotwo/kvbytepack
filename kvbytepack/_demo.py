"""Built-in realistic 10-turn coding-agent trace for zero-setup CLI demos."""
from __future__ import annotations

import copy
from typing import Any, Dict, List

_STATIC_SYSTEM_GUIDE = """You are an autonomous software engineering agent operating inside a sandboxed repository workspace.
Follow these engineering rules strictly across all turns:
1. Read target source files and test suites before modifying code. Never guess API signatures or module paths from memory.
2. Keep edits minimal, local, and reversible. Preserve existing public contracts, CLI flags, wire formats, and docstrings unless explicitly asked to change them.
3. Never duplicate validation, parsing, or formatting logic across modules. Extract shared helpers with explicit types and narrow responsibilities.
4. Run the full test suite and packaging checks after your final edit. Only report test counts, timings, and exit codes that you directly observed.
5. Never commit API keys, tokens, credentials, or internal hostnames into tracked files.

Repository layout and coding conventions:
- Core library modules reside under the package root with Python 3.9+ compatibility using `from __future__ import annotations`.
- Wire formats must preserve exact backward compatibility for existing headers (`KVZ1` and `KBL1`).
- Performance claims must distinguish component microbenchmarks from end-to-end serving latency and state exact hardware, software stack, and corpus boundaries.
- Error handling at system boundaries must fail loudly with explicit error types rather than returning partial or silently corrupted payloads.

Tool usage policy:
- Prefer `search_code` and `read_file` with bounded line ranges before loading large files.
- Use `run_command` with short timeouts for deterministic builds, linters, and targeted test runs.
- Summarize modified files, verification commands, and remaining risks concisely at the end of each task.
""" + (
    "\nAdditional architecture invariants for KV cache and serialization paths:\n"
    + "\n".join(
        f"- Invariant {i:02d}: Validate record headers, payload alignment, and CRC/SHA256 integrity before writing to destination buffers."
        for i in range(1, 35)
    )
)

_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a bounded range of lines from a workspace file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or repo-relative path."},
                "start_line": {"type": "integer", "description": "1-based inclusive start line."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact target snippet inside an existing source file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to modify."},
                "target": {"type": "string", "description": "Exact substring to replace."},
                "replacement": {"type": "string", "description": "Replacement substring."},
            },
            "required": ["path", "target", "replacement"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Destination file path."},
                "content": {"type": "string", "description": "UTF-8 file contents."},
                "overwrite": {"type": "boolean", "description": "Allow replacing existing file."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "search_code",
        "description": "Search symbols or regex patterns across repository source files.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression pattern."},
                "glob": {"type": "string", "description": "Optional filename filter."},
                "max_results": {"type": "integer", "description": "Maximum matching lines."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_command",
        "description": "Execute a shell command in the workspace sandbox.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command line to execute."},
                "timeout_sec": {"type": "integer", "description": "Execution timeout in seconds."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run pytest targets and collect pass/fail counts and tracebacks.",
        "input_schema": {
            "type": "object",
            "properties": {
                "targets": {"type": "array", "items": {"type": "string"}, "description": "Test files or node IDs."},
                "fail_fast": {"type": "boolean", "description": "Stop on first failure."},
            },
            "required": ["targets"],
        },
    },
    {
        "name": "git_status",
        "description": "Inspect modified, staged, and untracked files in git.",
        "input_schema": {
            "type": "object",
            "properties": {
                "short": {"type": "boolean", "description": "Emit concise porcelain format."},
            },
            "required": [],
        },
    },
    {
        "name": "git_diff",
        "description": "Show unified diff for staged or unstaged changes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Optional file filter."},
                "staged": {"type": "boolean", "description": "Diff index against HEAD."},
            },
            "required": [],
        },
    },
    {
        "name": "list_dir",
        "description": "List files and directories under a repository path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path."},
                "depth": {"type": "integer", "description": "Maximum traversal depth."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "check_lint",
        "description": "Run static type checking and style linting across changed modules.",
        "input_schema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "description": "Files to check."},
                "strict": {"type": "boolean", "description": "Enable strict type rules."},
            },
            "required": ["paths"],
        },
    },
    {
        "name": "web_search",
        "description": "Query documentation or release notes on public engineering registries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords."},
                "domain": {"type": "string", "description": "Optional domain restriction."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_url",
        "description": "Fetch clean Markdown text from a public technical specification URL.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP or HTTPS URL."},
                "max_chars": {"type": "integer", "description": "Maximum returned character budget."},
            },
            "required": ["url"],
        },
    },
]

_TURN_PROMPTS = [
    "Inspect pyproject.toml and summarize the package dependencies.",
    "Check kvbytepack/codec.py for any missing bounds checks on payload_size.",
    "Locate all callers of zip_tensor in tests/ and verify error handling.",
    "Run the existing CPU smoke test and report the sha256 digest.",
    "Review examples/aibrix_layout/adapter.py for KBL1 length validation.",
    "Check bench/compare_cpu.py to see how AB/BA round alternation works.",
    "Verify that kvzip backwards-compatibility tests pass under Python 3.12.",
    "Check MANIFEST.in to confirm all benchmark CSVs are packaged.",
    "Inspect .github/workflows/test.yml for wheel installation checks.",
    "Summarize the final verification checklist before tagging a release.",
]


def build_demo_trace() -> List[Dict[str, Any]]:
    """Generate a 10-turn coding-agent trace with realistic cache-busting bugs."""
    records: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []

    for turn, prompt in enumerate(_TURN_PROMPTS):
        if turn > 0:
            history.append({"role": "user", "content": _TURN_PROMPTS[turn - 1]})
            history.append(
                {
                    "role": "assistant",
                    "content": f"Completed step {turn}: verified files and recorded checks.",
                }
            )

        messages = [*copy.deepcopy(history), {"role": "user", "content": prompt}]
        rotated_tools = copy.deepcopy(_TOOL_DEFINITIONS)
        shift = turn % len(rotated_tools)
        if shift:
            rotated_tools = rotated_tools[shift:] + rotated_tools[:shift]

        system_text = (
            f"Current time: 2026-12-04T15:{turn:02d}:12Z\n"
            f"Request ID: req_demo_{turn:02d}_9f4c2a1b{turn:04x}\n\n"
            + _STATIC_SYSTEM_GUIDE
        )

        # Estimate realistic token count (~5,000+ tokens in system + tools + growing history)
        approx_tokens = (
            len(system_text)
            + len(str(rotated_tools))
            + sum(len(m["content"]) for m in messages)
        ) // 4

        records.append(
            {
                "session_id": "agent-demo-01",
                "turn": turn,
                "request": {
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 512,
                    "system": system_text,
                    "tools": rotated_tools,
                    "messages": messages,
                },
                "response": {
                    "usage": {
                        "input_tokens": approx_tokens,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 64,
                    }
                },
            }
        )
    return records
