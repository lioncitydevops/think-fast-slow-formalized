import re
from typing import List, Optional


def _option_pattern(opt: str) -> str:
    """Build a boundary-safe regex pattern that works for symbols like '$0.05' or '50%'."""
    escaped = re.escape(opt)
    prefix = r"(?<!\w)" if opt and opt[0].isalnum() else r"(?<!\S)"
    if opt and opt[-1].isdigit():
        suffix = r"(?![\w\.])"
    elif opt and opt[-1].isalnum():
        suffix = r"(?!\w)"
    else:
        suffix = r"(?!\S)"
    return prefix + escaped + suffix


def _normalize_text(text: str) -> str:
    """Strip common Markdown / LaTeX wrappers that obscure exact option tokens."""
    cleaned = text.replace("\\$", "$")
    cleaned = re.sub(r"\\boxed\{([^}]*)\}", r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    return cleaned


def _find_option_in_text(text: str, options_clean: List[str]) -> Optional[str]:
    """Find the last-mentioned matching option in text (longest options checked first)."""
    norm = _normalize_text(text)
    # Sort longest-first so '$1.00' or '100 minutes' beats shorter prefixes
    ordered = sorted(options_clean, key=len, reverse=True)
    best_opt: Optional[str] = None
    best_pos = -1
    for opt in ordered:
        for m in re.finditer(_option_pattern(opt), norm, re.IGNORECASE):
            if m.start() >= best_pos:
                best_pos = m.start()
                best_opt = opt
    if best_opt is not None:
        return best_opt
    # Secondary substring match (handles punctuation like "($0.05)." or "$0.05,")
    for opt in ordered:
        idx = norm.lower().rfind(opt.lower())
        if idx >= 0 and idx >= best_pos:
            best_pos = idx
            best_opt = opt
    return best_opt


def extract_answer(
    text: str,
    options: List[str],
    reasoning_trace: Optional[str] = None,
) -> str:
    """
    Parse final answer from model output or reasoning trace according to Table 1:
    "free text; answer parsed from final line".
    """
    if not options:
        return ""

    options_clean = [opt.strip() for opt in options]
    opt_lower_map = {opt.lower(): opt for opt in options_clean}

    # 1. Check final lines of text (inspect up to last 3 non-empty lines, bottom-up)
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    for line in reversed(lines[-3:]):
        norm_line = _normalize_text(line)

        # Pattern: Answer: [Choice] or Option: [Choice] or The answer is [Choice]
        match = re.search(
            r"(?:final\s+answer|answer|choice|option|result)\s*(?:is|:|=)\s*(.+)$",
            norm_line,
            re.IGNORECASE,
        )
        if match:
            candidate = match.group(1).strip().strip("[]().'\"*")
            if candidate.lower() in opt_lower_map:
                return opt_lower_map[candidate.lower()]
            found = _find_option_in_text(candidate, options_clean)
            if found:
                return found

        # Direct exact match on line
        clean_line = norm_line.strip("[]().'\"* \t")
        if clean_line.lower() in opt_lower_map:
            return opt_lower_map[clean_line.lower()]

        found = _find_option_in_text(norm_line, options_clean)
        if found:
            return found

    # 2. Check full text if final lines didn't yield an exact match
    norm_full = _normalize_text(text)
    for opt in sorted(options_clean, key=len, reverse=True):
        if re.search(
            r"(?:final answer|answer is|correct choice is|answer:)\s*[:=]?\s*" + re.escape(opt),
            norm_full,
            re.IGNORECASE,
        ):
            return opt

    found_full = _find_option_in_text(norm_full, options_clean)
    if found_full:
        return found_full

    # 3. Fallback to reasoning trace if text was truncated at budget boundary
    if reasoning_trace:
        r_lines = [l.strip() for l in reasoning_trace.strip().split("\n") if l.strip()]
        for line in reversed(r_lines[-6:]):
            norm_r = _normalize_text(line)
            if re.search(r"(?:therefore|thus|hence|conclude|answer|final|cost|equals|=)", norm_r, re.IGNORECASE):
                found_r = _find_option_in_text(norm_r, options_clean)
                if found_r:
                    return found_r
        found_r_any = _find_option_in_text("\n".join(r_lines[-6:]), options_clean)
        if found_r_any:
            return found_r_any

    # 4. Fallback to first option if nothing matched
    return options_clean[0]
