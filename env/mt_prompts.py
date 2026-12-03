"""
Smoldataenv/env/mt_prompts.py

Multi-turn prompt templates, bash tool schema, Qwen2.5 `<tool_call>` parser,
and `<tool_response>` formatter.

Aligned 100% character-for-character with `FineEnvs/SmolDataEnvs-sft` so Stage 1
(Multi-Turn SFT), Stage 2 (Multi-Turn GRPO), and Multi-Turn Evaluation share the
exact same system prompt, user prompt, tool definition, and observation format.
"""

from __future__ import annotations

import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# 1. Exact Tool Schema & Prompts from FineEnvs/SmolDataEnvs-sft
# ---------------------------------------------------------------------------

BASH_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a shell command in the sandbox and return its combined stdout+stderr. "
                "The shell is non-stateful between calls (each call is a fresh `bash -c`). "
                "Use it to explore files (ls, head, cat), run Python (`python3 -c ...`), "
                'and write the final answer (`echo -n "<value>" > /workdir/answer.txt`).'
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

MT_SYSTEM_PROMPT = (
    "You are an autonomous data-analysis agent operating in a sandboxed Linux container. "
    "Your only tool is `bash`. The dataset files are in /home/user/input/. "
    "Python 3 + pandas + numpy + scikit-learn + scipy are pre-installed.\n\n"
    "Work the problem step-by-step: first inspect the data (ls, head, shape, dtypes), "
    "then plan, then compute, then submit.\n\n"
    "To submit your final answer you MUST call the `bash` tool to write it to "
    '/workdir/answer.txt, e.g. `echo -n "<value>" > /workdir/answer.txt`. '
    "Keep the answer short and concise. Do NOT end your turn without submitting."
)

MT_USER_PROMPT_TEMPLATE = (
    "You are a data-analysis agent working in a sandbox. Use your code-execution tool "
    "to inspect the files and compute the answer.\n\n"
    "Files (in {input_dir}, no subfolders):\n"
    "{files}\n\n"
    "Installed: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn, statsmodels, "
    "tabulate, sqlite3, plotly (pip install more if needed).\n\n"
    "Question:\n"
    "{question}\n\n"
    "Work it out step by step — inspect the data first (head, shape, dtypes), then compute.\n\n"
    "Answer with a single clean value: a bare number (no commas or units, e.g. 95293), "
    "a short label, yes/no, or a comma-separated list. Keep decimal precision. "
    "If there's no applicable answer, write: Not Applicable\n\n"
    'Write only that value to /workdir/answer.txt (e.g. `echo -n "<value>" > /workdir/answer.txt`), then stop.'
)


def build_mt_prompt(row: dict, input_dir: str = "/home/user/input") -> list[dict[str, str]]:
    """
    Convert one `FineEnvs/SmolDataEnvs` row into the exact multi-turn chat message
    list used during SFT (`FineEnvs/SmolDataEnvs-sft`).
    """
    if row.get("files"):
        files_text = "\n".join(f"- {filename}" for filename in row["files"])
    else:
        files_text = (
            f"- (No file list provided; run `ls {input_dir}` first to inspect the staged files.)"
        )

    return [
        {"role": "system", "content": MT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": MT_USER_PROMPT_TEMPLATE.format(
                input_dir=input_dir,
                files=files_text,
                question=row["question"],
            ),
        },
    ]


def prompt_lookup_key(prompt: list[dict[str, Any]] | str) -> str:
    """
    Deterministic key mapping a TRL `rollout_func` prompt back to its dataset
    metadata (`bucket_prefix`, `task_id`).
    """
    if isinstance(prompt, str):
        return prompt
    if not prompt:
        return ""
    return f"{prompt[0].get('content', '')}\n<<<USER>>>\n{prompt[-1].get('content', '')}"


# ---------------------------------------------------------------------------
# 2. Qwen2.5 `<tool_call>` Parser & `<tool_response>` Formatter
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_bash_tool_calls(text: str) -> tuple[list[str], bool]:
    """
    Extract all `bash` tool call commands from a Qwen2.5 assistant turn.

    Supports:
      - Standard Qwen2.5 format:
        <tool_call>
        {"name": "bash", "arguments": {"command": "ls /home/user/input"}}
        </tool_call>
      - Stringified JSON `arguments`:
        {"name": "bash", "arguments": "{\"command\": \"ls\"}"}
      - Ignores `<think>...</think>` blocks if present.

    Returns:
        (commands, had_malformed_call)
        - `commands`: list of bash command strings to execute in order.
        - `had_malformed_call`: True if `<tool_call>` tags were present but at
          least one could not be parsed as a valid `bash` tool call.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    matches = _TOOL_CALL_RE.findall(cleaned)
    if not matches:
        return [], False

    commands: list[str] = []
    malformed = False

    for raw_block in matches:
        raw_block = raw_block.strip()
        try:
            payload = json.loads(raw_block)
        except json.JSONDecodeError:
            malformed = True
            continue

        if not isinstance(payload, dict):
            malformed = True
            continue

        # Accept both {"name": "bash", "arguments": {...}} and {"function": {"name": ...}}
        if "function" in payload and isinstance(payload["function"], dict):
            payload = payload["function"]

        name = payload.get("name")
        args = payload.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                malformed = True
                continue

        if name != "bash" or not isinstance(args, dict):
            malformed = True
            continue

        cmd = args.get("command")
        if isinstance(cmd, str) and cmd.strip():
            commands.append(cmd)
        else:
            malformed = True

    return commands, malformed


def format_tool_observation(output: str, exit_code: int) -> str:
    """
    Format bash stdout/stderr + exit code to match `FineEnvs/SmolDataEnvs-sft`.
    """
    if not output or not output.strip():
        return f"(empty output, rc={exit_code})"
    if exit_code != 0 and f"rc={exit_code}" not in output and f"exit_code={exit_code}" not in output:
        return f"{output.rstrip()}\n[exit_code={exit_code}]"
    return output


def format_qwen_tool_response_turn(observation: str, ended_with_eos: bool = True) -> str:
    """
    Render the exact Qwen2.5 token sequence bridging an assistant `<tool_call>`
    turn into the next assistant turn.

    Matches `abhinav0231/Lily-1.5b-v0.3`'s chat template verbatim:
      ...<|im_end|>\n<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n<|im_start|>assistant\n
    """
    prefix = "\n" if ended_with_eos else "<|im_end|>\n"
    return (
        f"{prefix}<|im_start|>user\n"
        f"<tool_response>\n{observation}\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
