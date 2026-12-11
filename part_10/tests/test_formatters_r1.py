import pytest
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
PART10_DIR = TEST_DIR.parent
sys.path.append(str(PART10_DIR))

from formatters_r1 import (
    format_reasoning_prompt,
    format_full_solution,
    extract_think_and_answer
)


def test_format_reasoning_prompt():
    prompt = format_reasoning_prompt("What is 10 + 20?")
    assert "### Instruction:\nWhat is 10 + 20?" in prompt
    assert "<think>" in prompt
    assert "<answer>" in prompt
    assert "### Response:\n" in prompt


def test_extract_strict_tags():
    text = "Some intro <think> 2 + 2 = 4 </think> <answer> 4 </answer> extra trailing text"
    thought, answer, is_strict = extract_think_and_answer(text)
    assert is_strict is True
    assert thought == "2 + 2 = 4"
    assert answer == "4"


def test_extract_multiline_tags():
    text = (
        "<think>\n"
        "Let the cost of apple be x.\n"
        "x + 5 = 12\n"
        "x = 7\n"
        "</think>\n"
        "<answer>\n"
        "7\n"
        "</answer>"
    )
    thought, answer, is_strict = extract_think_and_answer(text)
    assert is_strict is True
    assert "x + 5 = 12" in thought
    assert answer == "7"


def test_extract_missing_tags():
    text = "I think the answer is 42."
    thought, answer, is_strict = extract_think_and_answer(text)
    assert is_strict is False
    assert thought is None
    assert answer is None

