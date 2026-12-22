"""Thinking-aware response parser and SymPy-backed exact math verifier for Path B.

Strictly separates `<think>...</think>` scratchpad reasoning from the final answer
so intermediate calculations or boxed expressions inside `<think>` never count as
the final answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class ParsedThinkingResponse:
    raw_text: str
    think_text: str
    answer_text: str
    has_open_think: bool
    has_closed_think: bool
    think_tokens: int
    answer_tokens: int
    total_tokens: int
    token_count_source: str  # "tokenizer" | "whitespace_est"


def _count_tokens(text: str, tokenizer: Any | None) -> tuple[int, str]:
    if not text:
        return 0, ("tokenizer" if tokenizer is not None else "whitespace_est")
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False)), "tokenizer"
    return len(text.split()), "whitespace_est"


def parse_thinking_response(
    raw_text: str,
    tokenizer: Any | None = None,
    *,
    expect_thinking: bool = True,
) -> ParsedThinkingResponse:
    """Split raw generation into `<think>` scratchpad and post-`</think>` final answer."""
    has_open = "<think>" in raw_text
    has_close = "</think>" in raw_text

    if has_close:
        before, after = raw_text.split("</think>", 1)
        if "<think>" in before:
            think_text = before.split("<think>", 1)[1].strip()
        else:
            think_text = before.strip()
        answer_text = after.strip()
    elif has_open:
        # Unclosed thinking trace (truncated inside scratchpad) -> empty final answer
        think_text = raw_text.split("<think>", 1)[1].strip()
        answer_text = ""
    else:
        think_text = ""
        answer_text = raw_text.strip() if not expect_thinking else raw_text.strip()

    t_tok, src = _count_tokens(think_text, tokenizer)
    a_tok, _ = _count_tokens(answer_text, tokenizer)
    tot_tok = t_tok + a_tok
    return ParsedThinkingResponse(
        raw_text=raw_text,
        think_text=think_text,
        answer_text=answer_text,
        has_open_think=has_open,
        has_closed_think=has_close,
        think_tokens=t_tok,
        answer_tokens=a_tok,
        total_tokens=tot_tok,
        token_count_source=src,
    )


def extract_last_boxed(text: str) -> str:
    """Extract content of the last balanced `\\boxed{...}` expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else ""


def extract_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    box = extract_last_boxed(text)
    if box:
        raw = box.replace(",", "").strip()
        m_n = re.search(r"-?\d+(?:\.\d+)?", raw)
        if m_n:
            return m_n.group(0)
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def extract_boxed_or_last_math(text: str) -> str:
    box = extract_last_boxed(text)
    if box:
        return box
    m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("$").strip()
    return ""


def normalize_latex_expr(s: str) -> str:
    """Normalize common LaTeX math formatting into SymPy-parseable form."""
    out = str(s).strip()
    out = out.replace("\\left", "").replace("\\right", "")
    out = out.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    out = out.replace("\\cdot", "*").replace("\\times", "*")
    out = out.replace("\\$", "").replace("$", "").replace(",", "")
    out = out.replace("\\%", "").replace("%", "")
    out = out.replace("\\text{", "").replace("\\mathrm{", "")
    out = out.replace("^\\circ", "").replace("\\circ", "")
    # Strip trailing period/semicolon
    out = out.strip().rstrip(".;")
    # Convert \sqrt{a} -> sqrt(a) BEFORE \frac so nested \frac{\sqrt{12}}{2} parses cleanly
    sqrt_pat = re.compile(r"\\sqrt\{([^{}]+)\}")
    for _ in range(4):
        nxt = sqrt_pat.sub(r"sqrt(\1)", out)
        if nxt == out:
            break
        out = nxt
    # Convert \frac{a}{b} -> ((a)/(b)) iteratively for nested braces
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    for _ in range(5):
        nxt = frac_pat.sub(r"((\1)/(\2))", out)
        if nxt == out:
            break
        out = nxt
    # Handle shorthand \frac12 -> ((1)/(2))
    out = re.sub(r"\\frac(\d)(\d)", r"((\1)/(\2))", out)
    out = out.replace("\\pi", "pi").replace("^", "**")
    return out.strip()


def _parse_numeric_or_sympy(raw: str) -> Any | None:
    import sympy as sp

    s = normalize_latex_expr(raw)
    if not s:
        return None
    # Strip stray unbalanced closing brace left by \text{...} stripping
    if s.endswith("}") and s.count("{") < s.count("}"):
        s = s[:-1].strip()
    try:
        return sp.sympify(s.replace(" ", ""))
    except Exception:
        return None


def math_answers_equivalent(pred: str, gold: str) -> bool:
    p_raw = str(pred).strip()
    g_raw = str(gold).strip()
    if not p_raw or not g_raw:
        return False
    p_norm = normalize_latex_expr(p_raw).replace(" ", "")
    g_norm = normalize_latex_expr(g_raw).replace(" ", "")
    if p_norm == g_norm:
        return True
    # Fast float check
    try:
        if abs(float(p_norm) - float(g_norm)) <= 1e-6:
            return True
    except ValueError:
        pass
    # SymPy exact symbolic check
    try:
        import sympy as sp
        ep = _parse_numeric_or_sympy(p_raw)
        eg = _parse_numeric_or_sympy(g_raw)
        if ep is not None and eg is not None:
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True
            if ep.is_number and eg.is_number:
                fp = complex(ep.evalf())
                fg = complex(eg.evalf())
                if abs(fp - fg) <= 1e-6:
                    return True
    except Exception:
        pass
    return False


def verify_math_thinking(
    raw_text: str,
    gold: str,
    *,
    style: str = "boxed",
    tokenizer: Any | None = None,
    expect_thinking: bool = True,
    max_tokens_budget: int = 2048,
    sweet_spot_tokens: int | None = None,
    truncated: bool = False,
) -> dict[str, Any]:
    """Parse `<think>...</think>` response and verify final answer AFTER `</think>`."""
    parsed = parse_thinking_response(raw_text, tokenizer=tokenizer, expect_thinking=expect_thinking)
    if expect_thinking and parsed.has_open_think and not parsed.has_closed_think:
        # Truncated inside <think> — strictly incorrect!
        return {
            "correct": False,
            "pred": "",
            "gold": gold,
            "has_open_think": True,
            "has_closed_think": False,
            "think_tokens": parsed.think_tokens,
            "answer_tokens": 0,
            "total_tokens": parsed.total_tokens,
            "truncated": True,
            "reward": -0.30,
        }
    target_text = parsed.answer_text
    pred = extract_gsm8k_number(target_text) if style == "gsm8k" else extract_boxed_or_last_math(target_text)
    correct = bool(math_answers_equivalent(pred, gold))

    # Adaptive token-efficiency shaped reward for Stage B3 RLVR
    if correct:
        if truncated:
            reward = 0.50
        elif sweet_spot_tokens is not None and parsed.total_tokens <= sweet_spot_tokens:
            reward = 1.25
        elif parsed.total_tokens <= max_tokens_budget:
            if sweet_spot_tokens is not None and max_tokens_budget > sweet_spot_tokens:
                frac = (max_tokens_budget - parsed.total_tokens) / float(max_tokens_budget - sweet_spot_tokens)
                reward = round(1.00 + 0.25 * max(0.0, min(1.0, frac)), 4)
            else:
                reward = 1.00
        else:
            reward = 0.60
    else:
        reward = -0.30 if truncated else 0.0

    return {
        "correct": correct,
        "pred": pred,
        "gold": gold,
        "has_open_think": parsed.has_open_think,
        "has_closed_think": parsed.has_closed_think,
        "think_tokens": parsed.think_tokens,
        "answer_tokens": parsed.answer_tokens,
        "total_tokens": parsed.total_tokens,
        "truncated": truncated,
        "reward": reward,
    }
