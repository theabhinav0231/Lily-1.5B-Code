"""
Smoldataenv/env/prompts.py

Prompt construction and Python code extraction for Smoldataenv.
Both GRPO training and pass@1 evaluation import from this single file so the model always sees the exact same prompt format.
"""


from __future__ import annotations
import re

# 1. System & User Prompt Templates
SYSTEM_PROMPT = (
    "You are a data analyst. You answer questions about CSV files by writing a short "
    "Python program and reading what it prints."
)

USER_PROMPT_TEMPLATE = """
{question}

The files are in {input_dir} and your program runs in that directory:
{files}

Write one Python program in a ```python block, then stop.

- Look at the data if you need to, then compute the answer.
- The LAST thing the program prints must be the answer on its own: a bare number (no commas or units), a short label, yes/no, or a comma-separated list.
- Keep it under 40 lines. pandas, numpy, scipy, sklearn and statsmodels are installed.
"""

def build_prompt(row: dict, input_dir: str = "/home/user/input") -> list[dict]:
    """
    Convert one Smoldataenv row into a chat-format message list.

    TRL's GRPOTrainer automatically applies the tokenizer's chat template (e.g. Qwen2.5's <|im_start|> / <|im_end|>) when given a list of
    {"role": ..., "content": ...} dicts.
    """

    if row.get("files"):
        files_text = "\n".join(f"- {filename}" for filename in row["files"])
    else:
        files_text = (
            f"- No file names were provided by the dataset. The data is still staged in "
            f"{input_dir}; list {input_dir} first, for example with "
            f"os.listdir('{input_dir}'), then read the discovered files."
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                question=row["question"],
                input_dir=input_dir,
                files=files_text,
            ),
        },
    ]


# 2. Completion Parsing & Code Extraction
_CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.S | re.I)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def _completion_to_text(completion: str | list[dict]) -> str:
    """
    Normalize TRL's completion format to a plain string.
    - During GRPO with conversational prompts, TRL passes: [{"role": "assistant", "content": "..."}]
    - During eval or dry runs, we often pass a plain string directly.
    """
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion or ""


def has_code_fence(completion: str | list[dict]) -> bool:
    """
    Return True if the model followed instructions and wrapped code in a fenced
    markdown block (```python ... ```). Used by `reward_format` in train/rewards.py.
    """
    text = _THINK_BLOCK_RE.sub("", _completion_to_text(completion))
    return bool(_CODE_BLOCK_RE.search(text))


def extract_code(completion: str | list[dict]) -> str:
    """
    Extract the Python program to execute in Daytona.

    Rule: the LAST fenced code block wins — models sometimes draft a quick
    snippet or explanation first and put the real solution in the final block.
    If there are no fences at all, return the cleaned text and let `compile()`
    in rollout.py decide whether it is valid Python.
    """
    text = _THINK_BLOCK_RE.sub("", _completion_to_text(completion))

    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()

    return text.strip()