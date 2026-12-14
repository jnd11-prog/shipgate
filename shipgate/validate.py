"""Check a suite before running it.

A malformed suite is dangerous in a release gate because most mistakes fail open: a case with no
checks always passes, a misspelled option is ignored, and "Critical" is not "critical". Every
problem is reported at once, before any API call is paid for.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

SEVERITIES = ("normal", "critical")
CASE_KEYS = {"id", "tag", "severity", "input", "checks", "comment"}
CHECK_KEYS = {
    "contains": {"value", "any_of", "case_sensitive"},
    "not_contains": {"value", "any_of", "case_sensitive"},
    "regex": {"pattern", "should_match", "case_sensitive"},
    "max_words": {"value"},
    "json_valid": {"required_keys"},
    "judge": {"rubric"},
}


def _text(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _text_list(x: Any) -> bool:
    return isinstance(x, list) and bool(x) and all(_text(i) for i in x)


def _check_problems(spec: Any) -> List[str]:
    if not isinstance(spec, dict):
        return ["must be an object"]
    kind = spec.get("type")
    if not isinstance(kind, str) or kind not in CHECK_KEYS:
        return [f"unknown type {kind!r} (expected one of {', '.join(CHECK_KEYS)})"]
    out = [f"unknown key {k!r}" for k in spec if k not in CHECK_KEYS[kind] | {"type", "comment"}]
    if kind in ("contains", "not_contains"):
        if ("value" in spec) == ("any_of" in spec):
            out.append("needs exactly one of 'value' or 'any_of'")
        elif "value" in spec and not _text(spec["value"]):
            out.append("'value' must be non-empty text")
        elif "any_of" in spec and not _text_list(spec["any_of"]):
            out.append("'any_of' must be a non-empty list of non-empty text")
    elif kind == "regex":
        if not _text(spec.get("pattern")):
            out.append("'pattern' must be non-empty text")
        else:
            try:
                re.compile(spec["pattern"])
            except re.error as e:
                out.append(f"invalid pattern: {e}")
    elif kind == "max_words":
        v = spec.get("value")
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            out.append("'value' must be a positive integer")
    elif kind == "json_valid":
        if "required_keys" in spec and not _text_list(spec["required_keys"]):
            out.append("'required_keys' must be a non-empty list of text")
    elif not _text(spec.get("rubric")):
        out.append("'rubric' must be non-empty text")
    for flag in ("case_sensitive", "should_match"):
        if flag in spec and not isinstance(spec[flag], bool):
            out.append(f"{flag!r} must be true or false")
    return out


def suite_problems(suite: Any) -> List[str]:
    """Return every problem found, or an empty list if the suite is safe to gate on."""
    if not isinstance(suite, dict):
        return ["suite must be a JSON object"]
    out: List[str] = []
    if not _text(suite.get("name")):
        out.append("suite needs a 'name'")
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        return out + ["suite needs a non-empty 'cases' list"]
    seen: Dict[str, int] = {}
    for n, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            out.append(f"case #{n}: must be an object")
            continue
        case_id = case.get("id")
        where = f"case {case_id!r}" if _text(case_id) else f"case #{n}"
        if not _text(case_id):
            out.append(f"{where}: needs an 'id'")
        elif case_id in seen:
            out.append(f"{where}: duplicate id (cases #{seen[case_id]} and #{n})")
        else:
            seen[case_id] = n
        out += [f"{where}: unknown key {k!r}" for k in case if k not in CASE_KEYS]
        if not _text(case.get("input")):
            out.append(f"{where}: needs an 'input'")
        if "tag" in case and not _text(case["tag"]):
            out.append(f"{where}: 'tag' must be non-empty text")
        if case.get("severity", "normal") not in SEVERITIES:
            out.append(f"{where}: severity {case['severity']!r} must be 'normal' or 'critical'")
        checks = case.get("checks")
        if not isinstance(checks, list) or not checks:
            out.append(f"{where}: needs at least one check (with none it would always pass)")
            continue
        for i, spec in enumerate(checks, 1):
            out += [f"{where}, check {i}: {p}" for p in _check_problems(spec)]
    return out
