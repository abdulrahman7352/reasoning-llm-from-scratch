"""Prompt formatting and response parsing utilities for DeepSeek-R1 style reasoning.
Provides XML tag extraction for <think> and <answer> blocks.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Tuple, Optional


REASONING_PROMPT_TEMPLATE = (
    "<s>\n"
    "### Instruction:\n{instruction}\n"
    "Solve this problem. Provide your detailed chain of thought inside <think> and </think> tags, "
    "and provide your final concise answer inside <answer> and </answer> tags.\n\n"
    "### Response:\n"
)

FULL_SOLUTION_TEMPLATE = (
    "<s>\n"
    "### Instruction:\n{instruction}\n"
    "Solve this problem. Provide your detailed chain of thought inside <think> and </think> tags, "
    "and provide your final concise answer inside <answer> and </answer> tags.\n\n"
    "### Response:\n<think>\n{thought}\n</think>\n<answer>\n{answer}\n</answer></s>"
)


@dataclass
class ReasoningExample:
    instruction: str
    ground_truth: str
    thought: Optional[str] = None


def format_reasoning_prompt(instruction: str) -> str:
    """Format prompt ready for autoregressive completion."""
    return REASONING_PROMPT_TEMPLATE.format(instruction=instruction.strip())


def format_full_solution(instruction: str, thought: str, answer: str) -> str:
    """Format full prompt + response with CoT tags."""
    return FULL_SOLUTION_TEMPLATE.format(
        instruction=instruction.strip(),
        thought=thought.strip(),
        answer=answer.strip()
    )


def extract_think_and_answer(response_text: str) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extracts the content of <think>...</think> and <answer>...</answer>.
    Returns:
        (thought, answer, is_strict_format)
    """
    # Strict regex pattern: <think>...</think> followed by <answer>...</answer>
    strict_pattern = r"<think>(.*?)</think>\s*<answer>(.*?)</answer>"
    match = re.search(strict_pattern, response_text, flags=re.DOTALL)
    
    if match:
        thought = match.group(1).strip()
        answer = match.group(2).strip()
        return thought, answer, True

    # Fallback / Partial extraction
    thought = None
    answer = None
    
    think_match = re.search(r"<think>(.*?)(?:</think>|$)", response_text, flags=re.DOTALL)
    if think_match:
        thought = think_match.group(1).strip()
        
    ans_match = re.search(r"<answer>(.*?)(?:</answer>|$)", response_text, flags=re.DOTALL)
    if ans_match:
        answer = ans_match.group(1).strip()
        
    return thought, answer, False

