import pytest
import sys
from pathlib import Path

# Add part_10 to pythonpath
TEST_DIR = Path(__file__).resolve().parent
PART10_DIR = TEST_DIR.parent
sys.path.append(str(PART10_DIR))

from verifiers import (
    compute_format_reward,
    compute_accuracy_reward,
    compute_r1_reward,
    normalize_numeric_string
)


def test_normalize_numeric_string():
    assert normalize_numeric_string("  42  ") == "42"
    assert normalize_numeric_string("$1,250") == "1250"
    assert normalize_numeric_string("42.0") == "42"
    assert normalize_numeric_string(" 3.14159 ") == "3.1416"
    assert normalize_numeric_string("Seven") == "seven"


def test_format_reward():
    valid = "<think> Let me add 2 and 3 </think> <answer> 5 </answer>"
    assert compute_format_reward(valid) == 0.5

    partial = "<think> Thinking here... </think> but no answer tag"
    assert compute_format_reward(partial) == 0.2

    no_tags = "The answer is obviously 5."
    assert compute_format_reward(no_tags) == -0.5


def test_accuracy_reward():
    assert compute_accuracy_reward("42", "42") == 1.0
    assert compute_accuracy_reward("$42.00", "42") == 1.0
    assert compute_accuracy_reward("Answer: 42", "42") == 0.8
    assert compute_accuracy_reward("99", "42") == -0.5
    assert compute_accuracy_reward(None, "42") == -0.5


def test_composite_r1_reward():
    resp_correct = "<think> Step 1: 5*5=25. Step 2: 25-10=15. </think>\n<answer> 15 </answer>"
    result = compute_r1_reward(resp_correct, "15")
    assert result["is_strict_format"] is True
    assert result["is_correct"] is True
    assert result["accuracy_reward"] == 1.0
    assert result["format_reward"] == 0.5
    assert result["reward"] > 1.5

    resp_wrong = "<think> 5+5=12 </think>\n<answer> 12 </answer>"
    res_wrong = compute_r1_reward(resp_wrong, "10")
    assert res_wrong["is_strict_format"] is True
    assert res_wrong["is_correct"] is False
    assert res_wrong["accuracy_reward"] == -0.5

