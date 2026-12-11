"""Reasoning Dataset Provider for RLVR Training.
Provides verifiable mathematical and logical reasoning questions with exact solutions.
"""
from __future__ import annotations
import random
from typing import List
from formatters_r1 import ReasoningExample


CORE_REASONING_PROBLEMS: List[ReasoningExample] = [
    ReasoningExample(
        instruction="What is 14 + 27?",
        thought="First add the tens: 10 + 20 = 30. Then add the units: 4 + 7 = 11. Sum: 30 + 11 = 41.",
        ground_truth="41"
    ),
    ReasoningExample(
        instruction="Compute the value of 8 * 7 - 12.",
        thought="Perform multiplication first: 8 * 7 = 56. Then subtract 12: 56 - 12 = 44.",
        ground_truth="44"
    ),
    ReasoningExample(
        instruction="Alice has 5 apples. She buys 3 boxes with 4 apples each. How many total apples does she have?",
        thought="First find apples in boxes: 3 * 4 = 12. Add her initial apples: 5 + 12 = 17.",
        ground_truth="17"
    ),
    ReasoningExample(
        instruction="Solve for x: 3 * x + 5 = 26.",
        thought="Subtract 5 from both sides: 3 * x = 21. Divide by 3: x = 21 / 3 = 7.",
        ground_truth="7"
    ),
    ReasoningExample(
        instruction="What is (18 + 6) / 4?",
        thought="Evaluate parentheses first: 18 + 6 = 24. Then divide: 24 / 4 = 6.",
        ground_truth="6"
    ),
    ReasoningExample(
        instruction="A runner runs 6 miles on Monday and twice as much on Tuesday. How many miles total?",
        thought="Tuesday's run: 6 * 2 = 12 miles. Total: 6 + 12 = 18 miles.",
        ground_truth="18"
    ),
    ReasoningExample(
        instruction="Calculate 9 * 9 - 31.",
        thought="Square of 9: 9 * 9 = 81. Subtract 31: 81 - 31 = 50.",
        ground_truth="50"
    ),
    ReasoningExample(
        instruction="What is the remainder when 47 is divided by 5?",
        thought="Divide 47 by 5: 5 * 9 = 45. The remainder is 47 - 45 = 2.",
        ground_truth="2"
    ),
]


def generate_synthetic_math_problem() -> ReasoningExample:
    """Generates procedural 2-step arithmetic problem."""
    op_type = random.choice(["add_mul", "sub_mul", "div_add"])
    if op_type == "add_mul":
        a = random.randint(2, 9)
        b = random.randint(2, 9)
        c = random.randint(5, 30)
        ans = a * b + c
        inst = f"Calculate {a} * {b} + {c}."
        thought = f"First multiply: {a} * {b} = {a * b}. Then add {c}: {a * b} + {c} = {ans}."
        return ReasoningExample(instruction=inst, thought=thought, ground_truth=str(ans))
    elif op_type == "sub_mul":
        a = random.randint(3, 9)
        b = random.randint(4, 9)
        c = random.randint(2, a * b - 1)
        ans = a * b - c
        inst = f"Evaluate {a} * {b} - {c}."
        thought = f"First calculate {a} * {b} = {a * b}. Subtract {c}: {a * b} - {c} = {ans}."
        return ReasoningExample(instruction=inst, thought=thought, ground_truth=str(ans))
    else:
        k = random.randint(2, 6)
        res = random.randint(2, 8)
        num = k * res
        c = random.randint(1, 15)
        ans = res + c
        inst = f"Compute ({num} / {k}) + {c}."
        thought = f"First divide {num} / {k} = {res}. Then add {c}: {res} + {c} = {ans}."
        return ReasoningExample(instruction=inst, thought=thought, ground_truth=str(ans))


def get_reasoning_dataset(n: int = 16) -> List[ReasoningExample]:
    """Returns a combined dataset of fixed benchmark questions and procedural questions."""
    problems = list(CORE_REASONING_PROBLEMS)
    while len(problems) < n:
        problems.append(generate_synthetic_math_problem())
    return problems[:n]

