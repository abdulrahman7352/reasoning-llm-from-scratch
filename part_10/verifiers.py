"""Rule-Based Verifiable Rewards (RLVR) Engine for DeepSeek-R1.
Provides deterministic scoring for reasoning format and mathematical correctness.
No neural reward model is required.
"""
from __future__ import annotations
import re
from typing import Dict, Any
from formatters_r1 import extract_think_and_answer


def normalize_numeric_string(s: str) -> str:
    """Strip currency symbols, commas, and trailing decimals like .0."""
    s = s.strip().replace("$", "").replace(",", "")
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return str(round(val, 4))
    except ValueError:
        return s.strip().lower()


def compute_format_reward(response_text: str) -> float:
    """
    Evaluates XML structure compliance.
    Strict compliance (<think>...</think><answer>...</answer>): +0.5
    Partial tags: +0.1 to +0.2
    No tags: -0.5
    """
    thought, answer, is_strict = extract_think_and_answer(response_text)
    if is_strict:
        return 0.5
    
    score = 0.0
    if "<think>" in response_text and "</think>" in response_text:
        score += 0.2
    elif "<think>" in response_text:
        score += 0.05
        
    if "<answer>" in response_text and "</answer>" in response_text:
        score += 0.2
    elif "<answer>" in response_text:
        score += 0.05
        
    return score if score > 0.0 else -0.5


def compute_accuracy_reward(extracted_answer: str | None, ground_truth: str) -> float:
    """
    Evaluates correctness of the extracted answer against ground truth.
    Exact or numerical equivalence: +1.0
    Incorrect: -0.5
    Missing answer: -0.5
    """
    if extracted_answer is None or not extracted_answer.strip():
        return -0.5
        
    norm_extracted = normalize_numeric_string(extracted_answer)
    norm_truth = normalize_numeric_string(ground_truth)
    
    if norm_extracted == norm_truth:
        return 1.0
    
    # Check if ground truth appears distinctly as the primary token in answer
    tokens = [t.strip() for t in re.split(r"[\s,=:]+", extracted_answer) if t.strip()]
    if any(normalize_numeric_string(tok) == norm_truth for tok in tokens):
        return 0.8
        
    return -0.5


def compute_thinking_length_bonus(thought: str | None, target_len: int = 15) -> float:
    """
    Gentle reward bonus encouraging test-time compute (longer intermediate reasoning traces).
    """
    if not thought:
        return 0.0
    # Reward up to +0.1 for writing at least `target_len` characters of reasoning
    ratio = min(1.0, len(thought) / float(target_len))
    return 0.1 * ratio


def compute_r1_reward(response_text: str, ground_truth: str) -> Dict[str, Any]:
    """
    Combines format, accuracy, and length rewards into a composite RLVR scalar.
    """
    thought, answer, is_strict = extract_think_and_answer(response_text)
    
    r_fmt = compute_format_reward(response_text)
    r_acc = compute_accuracy_reward(answer, ground_truth)
    r_len = compute_thinking_length_bonus(thought)
    
    total_reward = r_fmt + r_acc + r_len
    
    is_correct = (r_acc >= 0.8)
    
    return {
        "reward": float(total_reward),
        "format_reward": float(r_fmt),
        "accuracy_reward": float(r_acc),
        "length_bonus": float(r_len),
        "is_correct": is_correct,
        "is_strict_format": is_strict,
        "thought": thought,
        "answer": answer,
    }

