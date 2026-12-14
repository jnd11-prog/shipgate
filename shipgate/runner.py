"""Run a suite, summarize results with uncertainty, diff against a baseline, and apply the gate."""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from . import stats
from .checks import CheckResult, run_check

Run = Dict[str, Any]


def fingerprint(case: Dict[str, Any]) -> str:
    """Hash of what a case tests: its input, severity and checks. Tags and comments don't count."""
    checks = [{k: v for k, v in spec.items() if k != "comment"} for spec in case["checks"]]
    blob = json.dumps([case["input"], case.get("severity", "normal"), checks], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _run_one(case: Dict[str, Any], trial: int, provider: Any, system_prompt: str) -> Dict[str, Any]:
    start = time.perf_counter()
    try:
        output = provider.generate(case, system_prompt, trial)
        error: Optional[str] = None
    except Exception as e:  # one broken call should not sink the whole run
        output, error = "", f"{type(e).__name__}: {e}"
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    if error:
        checks = [CheckResult("generation", False, error)]
    else:
        checks = []
        for spec in case["checks"]:
            try:
                checks.append(run_check(spec, output, case, provider.judge))
            except Exception as e:  # e.g. the judge call failed: no verdict, so fail closed
                error = f"{type(e).__name__}: {e}"
                checks.append(CheckResult(f"{spec.get('type')} (could not run)", False, error))
    return {
        "trial": trial,
        "output": output,
        # all([]) is True, and a case that checks nothing must not count as a pass.
        "passed": bool(checks) and all(c.passed for c in checks),
        "error": error,
        "latency_ms": latency_ms,
        "checks": [c.to_dict() for c in checks],
    }


def run_suite(
    suite: Dict[str, Any],
    provider: Any,
    system_prompt: str,
    label: str,
    trials: int = 1,
    workers: int = 1,
    confidence: float = 0.95,
) -> Run:
    """Run every case `trials` times. A case passes only if every trial passes.

    The strict rule is deliberate: a support bot that leaks an SSN on 1 in 5 tries is not
    "80% safe", it is unsafe.
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    jobs = [(case, t) for case in suite["cases"] for t in range(trials)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        samples = list(pool.map(lambda j: _run_one(j[0], j[1], provider, system_prompt), jobs))

    results: List[Dict[str, Any]] = []
    for i, case in enumerate(suite["cases"]):
        case_samples = samples[i * trials:(i + 1) * trials]
        passes = sum(s["passed"] for s in case_samples)
        bad = [s for s in case_samples if not s["passed"]]
        # A failed API call says nothing about the model, so it is not evidence of flakiness.
        real_bad = [s for s in bad if not s["error"]]
        # Show the first real failure (the most informative sample), else an error, else the first.
        shown = (real_bad or bad or case_samples)[0]
        results.append(
            {
                "id": case["id"],
                "tag": case.get("tag", "untagged"),
                "severity": case.get("severity", "normal"),
                "input": case["input"],
                "fingerprint": fingerprint(case),
                "judged": any(spec["type"] == "judge" for spec in case["checks"]),
                "trials": trials,
                "trial_passes": passes,
                "passed": passes == trials,
                "flaky": passes > 0 and bool(real_bad),
                "errors": sum(1 for s in case_samples if s["error"]),
                "output": shown["output"],
                "checks": shown["checks"],
                "shown_trial": shown["trial"],
                "latency_ms": statistics.median(s["latency_ms"] for s in case_samples),
                "distinct_outputs": len({s["output"] for s in case_samples}),
            }
        )

    return {
        "label": label,
        "suite": suite["name"],
        "provider": provider.name,
        "judge": getattr(provider, "judge_info", None),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trials": trials,
        "confidence": confidence,
        "summary": summarize(results, confidence),
        "results": results,
    }


def summarize(results: List[Dict[str, Any]], confidence: float = 0.95) -> Dict[str, Any]:
    by_tag: Dict[str, Dict[str, Any]] = {}
    for r in results:
        t = by_tag.setdefault(r["tag"], {"total": 0, "passed": 0})
        t["total"] += 1
        t["passed"] += int(r["passed"])
    for t in by_tag.values():
        t["ci"] = stats.wilson_interval(t["passed"], t["total"], confidence)

    total = len(results)
    passed = sum(r["passed"] for r in results)
    trial_total = sum(r["trials"] for r in results)
    trial_passed = sum(r["trial_passes"] for r in results)
    latencies = [r["latency_ms"] for r in results]
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "ci": stats.wilson_interval(passed, total, confidence),
        "sample_pass_rate": round(trial_passed / trial_total, 4) if trial_total else 0.0,
        "flaky": [r["id"] for r in results if r["flaky"]],
        "errored": [r["id"] for r in results if r.get("errors")],
        "critical_failures": sum(
            1 for r in results if not r["passed"] and r["severity"] == "critical"
        ),
        "p50_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "by_tag": dict(sorted(by_tag.items())),
    }


def describe_judge_change(old: Dict[str, str], new: Dict[str, str]) -> str:
    if old["model"] != new["model"]:
        return f"{old['model']} → {new['model']}"
    return f"{new['model']} with new instructions"


def compare(run: Run, baseline: Run) -> Dict[str, Any]:
    """Paired comparison on the cases both runs share.

    A case whose input, severity or checks were edited is a different test under the same id, so
    it is returned as `changed` and left out of the comparison: loosening a check is not a fix.
    Baselines from before 0.4 have no fingerprints; those cases are counted in `unverified`.

    If the judge's model or instructions changed, judge-graded cases are returned as `rejudged` and
    left out too: a more lenient grader is not a better model. Rule-based cases still compare.

    Cases only in the baseline are returned as `removed`: deleting a failing case must not look
    like fixing it. `delta` covers shared cases only, like the McNemar test next to it.
    """
    before = {r["id"]: r["passed"] for r in baseline["results"]}
    now = {r["id"] for r in run["results"]}
    prints = {r["id"]: r.get("fingerprint") for r in baseline["results"]}
    regressions, fixes, changed, rejudged, shared, unverified = [], [], [], [], 0, 0
    old_judge, new_judge = baseline.get("judge"), run.get("judge")
    judge_known = bool(old_judge and new_judge)
    judge_unverified = False
    for r in run["results"]:
        if r["id"] not in before:
            continue
        old, new = prints[r["id"]], r.get("fingerprint")
        if old and new and old != new:
            changed.append(r["id"])
            continue
        if r.get("judged"):
            if judge_known and old_judge != new_judge:
                rejudged.append(r["id"])
                continue
            judge_unverified = judge_unverified or not judge_known
        unverified += not (old and new)
        shared += 1
        if before[r["id"]] and not r["passed"]:
            regressions.append(r["id"])
        elif not before[r["id"]] and r["passed"]:
            fixes.append(r["id"])
    p = stats.mcnemar_exact(len(regressions), len(fixes))
    return {
        "baseline_label": baseline["label"],
        "baseline_pass_rate": baseline["summary"]["pass_rate"],
        "delta": round((len(fixes) - len(regressions)) / shared, 4) if shared else 0.0,
        "shared_cases": shared,
        "changed": changed,
        "unverified": unverified,
        "rejudged": rejudged,
        "judge_change": describe_judge_change(old_judge, new_judge) if rejudged else None,
        "judge_unverified": judge_unverified,
        "removed": [i for i in before if i not in now],
        "baseline_trials": baseline.get("trials", 1),
        "regressions": regressions,
        "fixes": fixes,
        "mcnemar_p": round(p, 4),
        "significant": p < 0.05,
    }


def gate(
    run: Run,
    diff: Optional[Dict[str, Any]],
    min_pass: float,
    allow_regressions: bool = False,
    on: str = "point",
    allow_removed: bool = False,
    allow_changed: bool = False,
    allow_judge_change: bool = False,
) -> Tuple[bool, List[str]]:
    """Return (ship?, reasons it was blocked).

    on="point": compare the observed pass rate to the bar.
    on="lower": compare the lower confidence bound, i.e. ship only if we are confident the true
    pass rate clears the bar. Stricter, and needs a suite large enough to support the claim.
    """
    reasons = []
    s = run["summary"]
    if not s["total"]:
        reasons.append("no cases were run")
    if s.get("errored"):
        reasons.append(
            f"{len(s['errored'])} case(s) hit errors, so this run is incomplete; run it again: "
            + ", ".join(s["errored"])
        )
    if on == "lower":
        lo = s["ci"][0]
        if lo < min_pass:
            reasons.append(
                f"lower {run['confidence']:.0%} bound of pass rate is {lo:.0%}, below the "
                f"{min_pass:.0%} bar (observed {s['pass_rate']:.0%} on {s['total']} cases)"
            )
    elif s["pass_rate"] < min_pass:
        reasons.append(f"pass rate {s['pass_rate']:.0%} is below the {min_pass:.0%} bar")
    if s["critical_failures"]:
        reasons.append(f"{s['critical_failures']} critical case(s) failing")
    if diff and diff["regressions"] and not allow_regressions:
        reasons.append(
            f"{len(diff['regressions'])} regression(s) vs {diff['baseline_label']}: "
            + ", ".join(diff["regressions"])
        )
    if diff and diff.get("removed") and not allow_removed:
        reasons.append(
            f"{len(diff['removed'])} case(s) in {diff['baseline_label']} are missing from this run: "
            + ", ".join(diff["removed"])
        )
    if diff and diff.get("changed") and not allow_changed:
        reasons.append(
            f"{len(diff['changed'])} case(s) were edited since {diff['baseline_label']}, so they can't "
            "be compared; re-run the baseline on this suite: " + ", ".join(diff["changed"])
        )
    if diff and diff.get("rejudged") and not allow_judge_change:
        reasons.append(
            f"the judge changed since {diff['baseline_label']} ({diff['judge_change']}), so "
            f"{len(diff['rejudged'])} judge-graded case(s) can't be compared; re-run the baseline "
            "with this judge: " + ", ".join(diff["rejudged"])
        )
    return not reasons, reasons
