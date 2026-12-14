"""The gate must never say SHIP because something was misspelled, missing or broken."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from shipgate import cli, providers
from shipgate.cli import main
from shipgate.providers import CachedProvider
from shipgate.runner import compare, fingerprint, gate, run_suite
from shipgate.validate import suite_problems

EXAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "support_bot", "suite.json")
OK = {"type": "contains", "value": "ok"}
BAD = {"type": "contains", "value": "nope"}
JUDGE = {"type": "judge", "rubric": "r"}


def case(case_id, *checks, **extra):
    return dict({"id": case_id, "input": "q", "checks": list(checks)}, **extra)


def suite(*cases, name="S"):
    return {"name": name, "cases": list(cases)}


class Fake:
    name = "fake"

    def __init__(self, generate=lambda trial: "ok", judge=lambda: (True, "fine")):
        self._generate, self._judge = generate, judge

    def generate(self, case, system_prompt, trial=0):
        return self._generate(trial)

    def judge(self, case, output, rubric):
        return self._judge()


def boom(*_):
    raise RuntimeError("503")


class ValidateTest(unittest.TestCase):
    def assertProblem(self, data, text):
        self.assertIn(text, "\n".join(suite_problems(data)))

    def test_example_suite_is_valid(self):
        with open(EXAMPLE) as f:
            self.assertEqual(suite_problems(json.load(f)), [])

    def test_mistakes_that_would_fail_open(self):
        self.assertProblem(suite(case("a")), "at least one check")
        self.assertProblem(suite(case("a", OK, severity="Critical")), "severity 'Critical'")
        self.assertProblem(suite(case("a", OK, sevrity="critical")), "unknown key 'sevrity'")
        self.assertProblem(suite(case("a", OK), case("a", OK)), "duplicate id")
        self.assertProblem(suite(case("a", {"type": "regex", "pattern": "x", "should_mach": False})), "'should_mach'")
        self.assertProblem(suite(case("a", {"type": "not_contains", "any_of": []})), "'any_of'")
        self.assertProblem(suite(case("a", {"type": "contains", "value": ""})), "'value'")

    def test_malformed_input_is_reported_not_raised(self):
        for data in (None, [], {}, suite(), suite(7), suite(case("a", 7)), suite(case("a", {"type": []})),
                     suite(case("a", {"type": "regex", "pattern": "("})),
                     suite(case("a", {"type": "max_words", "value": True})),
                     suite(case(["a"], OK)), suite(case("a", OK, severity=[]))):
            self.assertTrue(suite_problems(data), data)

    def test_reports_every_problem_at_once(self):
        self.assertEqual(len(suite_problems(suite(case("a"), case("b", {"type": "nope"})))), 2)


class ErrorsTest(unittest.TestCase):
    def test_judge_error_does_not_sink_the_run(self):
        run = run_suite(suite(case("a", OK), case("b", JUDGE)), Fake(judge=boom), "", "x")
        self.assertEqual([r["passed"] for r in run["results"]], [True, False])
        self.assertEqual(run["summary"]["errored"], ["b"])

    def test_errors_block_even_when_the_bar_is_met(self):
        run = run_suite(suite(case("a", OK), case("b", JUDGE)), Fake(judge=boom), "", "x")
        ship, reasons = gate(run, None, 0.5)
        self.assertFalse(ship)
        self.assertIn("incomplete", reasons[0])

    def test_error_is_not_flakiness_and_real_failure_is_shown(self):
        run = run_suite(suite(case("a", OK)), Fake(lambda t: boom() if t == 0 else "ok"), "", "x", trials=3)
        self.assertEqual(run["summary"]["flaky"], [])
        self.assertEqual(run["results"][0]["errors"], 1)
        mixed = run_suite(suite(case("a", OK)), Fake(lambda t: [boom, lambda: "no", lambda: "ok"][t]()),
                          "", "x", trials=3)
        self.assertEqual(mixed["summary"]["flaky"], ["a"])
        self.assertEqual(mixed["results"][0]["output"], "no")

    def test_empty_checks_and_empty_suite_do_not_pass(self):
        self.assertFalse(run_suite(suite(case("a")), Fake(), "", "x")["results"][0]["passed"])
        self.assertFalse(gate(run_suite(suite(), Fake(), "", "x"), None, 0.0)[0])


class CompareTest(unittest.TestCase):
    def test_removed_case_blocks_unless_allowed(self):
        base = run_suite(suite(case("a", OK), case("b", BAD)), Fake(), "", "base")
        run = run_suite(suite(case("a", OK)), Fake(), "", "new")
        diff = compare(run, base)
        self.assertEqual((diff["removed"], diff["delta"]), (["b"], 0.0))
        self.assertFalse(gate(run, diff, 0.85)[0])
        self.assertTrue(gate(run, diff, 0.85, allow_removed=True)[0])

    def test_delta_ignores_new_cases(self):
        base = run_suite(suite(case("a", OK)), Fake(), "", "base")
        run = run_suite(suite(case("a", OK), case("new", BAD)), Fake(), "", "new")
        self.assertEqual(compare(run, base)["delta"], 0.0)


class ChangedCaseTest(unittest.TestCase):
    def runs(self, before, after):
        return (run_suite(suite(*after), Fake(), "", "new"), run_suite(suite(*before), Fake(), "", "base"))

    def test_loosened_check_is_not_a_fix(self):
        run, base = self.runs([case("a", OK), case("b", BAD)], [case("a", OK), case("b", OK)])
        diff = compare(run, base)
        self.assertEqual((diff["changed"], diff["fixes"], diff["shared_cases"], diff["delta"]), (["b"], [], 1, 0.0))
        ship, reasons = gate(run, diff, 0.85)
        self.assertFalse(ship)
        self.assertIn("edited since base", reasons[0])
        self.assertTrue(gate(run, diff, 0.85, allow_changed=True)[0])

    def test_allow_changed_still_blocks_other_regressions(self):
        run, base = self.runs([case("a", OK), case("b", BAD)], [case("a", OK), case("b", OK)])
        run["results"][0]["passed"] = False
        self.assertFalse(gate(run, compare(run, base), 0.0, allow_changed=True)[0])

    def test_what_counts_as_a_change(self):
        a = case("a", OK)
        same = [case("z", OK, tag="t", comment="c"), case("a", dict(OK, comment="why")), case("a", OK, severity="normal")]
        different = [case("a", BAD), case("a", OK, OK), case("a", OK, severity="critical"), dict(a, input="other")]
        self.assertTrue(all(fingerprint(c) == fingerprint(a) for c in same))
        self.assertTrue(all(fingerprint(c) != fingerprint(a) for c in different))

    def test_old_baseline_is_compared_but_flagged(self):
        run, base = self.runs([case("a", OK)], [case("a", OK)])
        del base["results"][0]["fingerprint"]
        diff = compare(run, base)
        self.assertEqual((diff["unverified"], diff["shared_cases"], diff["changed"]), (1, 1, []))
        self.assertTrue(gate(run, diff, 0.85)[0])


class JudgeChangeTest(unittest.TestCase):
    def runs(self, old, new):
        out = []
        for info, verdict in ((old, False), (new, True)):  # same answers; only the grading differs
            p = Fake(judge=lambda verdict=verdict: (verdict, ""))
            p.judge_info = info
            out.append(run_suite(suite(case("rule", OK), case("tone", JUDGE)), p, "", "r"))
        return out

    def test_lenient_judge_is_not_a_fix(self):
        base, run = self.runs({"model": "a"}, {"model": "b"})
        diff = compare(run, base)
        self.assertEqual((diff["rejudged"], diff["fixes"], diff["shared_cases"]), (["tone"], [], 1))
        ship, reasons = gate(run, diff, 0.85)
        self.assertFalse(ship)
        self.assertIn("a → b", reasons[0])
        self.assertTrue(gate(run, diff, 0.85, allow_judge_change=True)[0])

    def test_new_instructions_are_a_new_judge(self):
        old = providers.describe_judge("m")
        with mock.patch.object(providers, "JUDGE_SYSTEM", "lenient"):
            new = providers.describe_judge("m")
        base, run = self.runs(old, new)
        self.assertIn("new instructions", compare(run, base)["judge_change"])

    def test_same_judge_compares_normally(self):
        base, run = self.runs({"model": "a"}, {"model": "a"})
        diff = compare(run, base)
        self.assertEqual((diff["rejudged"], diff["fixes"], diff["judge_unverified"]), ([], ["tone"], False))

    def test_rule_only_suite_ignores_the_judge(self):
        base, run = self.runs({"model": "a"}, {"model": "b"})
        for r in (base, run):
            r["results"] = r["results"][:1]
        self.assertTrue(gate(run, compare(run, base), 0.85)[0])

    def test_unrecorded_judge_is_flagged(self):
        base, run = self.runs(None, {"model": "b"})
        diff = compare(run, base)
        self.assertEqual((diff["judge_unverified"], diff["rejudged"]), (True, []))

    def test_live_provider_reports_its_judge_through_the_cache(self):
        live = object.__new__(providers.AnthropicProvider)  # skips __init__, which needs the SDK
        live.name, live.judge_model = "anthropic:m", "j"
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(CachedProvider(live, d).judge_info, providers.describe_judge("j"))


class JudgeCacheTest(unittest.TestCase):
    def test_new_judge_instructions_miss_the_cache(self):
        calls = []
        fake = Fake(judge=lambda: (calls.append(1) or True, "ok"))
        with tempfile.TemporaryDirectory() as d:
            p = CachedProvider(fake, d)
            p.judge(case("a"), "out", "r")
            p.judge(case("a"), "out", "r")
            self.assertEqual(len(calls), 1)
            with mock.patch.object(providers, "JUDGE_SYSTEM", "stricter"):
                p.judge(case("a"), "out", "r")
            self.assertEqual(len(calls), 2)


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def path(self, name, data=None):
        p = os.path.join(self.dir, name)
        if data is not None:
            with open(p, "w") as f:
                f.write(data if isinstance(data, str) else json.dumps(data))
        return p

    def cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def run_cmd(self, data, *extra):
        return self.cli("run", self.path("s.json", data), "--prompt", self.path("p.txt", "x"), "--mock",
                        self.path("m.json", {"a": {"output": "ok"}}), "--out", self.dir, *extra)

    def test_validate_command(self):
        self.assertEqual(self.cli("validate", EXAMPLE)[0], 0)
        self.assertEqual(self.cli("validate", self.path("s.json", suite(case("a"))))[0], 2)

    def test_bad_input_exits_2_not_1(self):
        good = suite(case("a", OK))
        self.assertEqual(self.cli("validate", self.path("missing.json"))[0], 2)
        self.assertEqual(self.cli("validate", self.path("junk.json", "{"))[0], 2)
        self.assertEqual(self.run_cmd(suite(case("a")))[0], 2)
        self.assertEqual(self.run_cmd(good, "--min-pass", "0")[0], 2)
        self.assertEqual(self.run_cmd(good, "--min-pass", "1", "--gate-on", "lower")[0], 2)
        self.assertEqual(self.run_cmd(good, "--baseline", self.path("b.json", {}))[0], 2)

    def test_min_pass_of_one_works(self):
        self.assertEqual(self.run_cmd(suite(case("a", OK)), "--min-pass", "1")[0], 0)

    def test_baseline_suite_and_trials(self):
        base = run_suite(suite(case("a", OK)), Fake(), "", "base")
        b = self.path("b.json", base)
        self.assertEqual(self.run_cmd(suite(case("a", OK), name="Other"), "--baseline", b)[0], 2)
        code, out = self.run_cmd(suite(case("a", OK)), "--baseline", b, "--trials", "3")
        self.assertEqual(code, 0)
        self.assertIn("comparison is biased", out)
        with open(self.path("p.html")) as f:
            self.assertIn("comparison is biased", f.read())

    def test_edited_case_blocks_and_is_reported(self):
        b = self.path("b.json", run_suite(suite(case("a", BAD)), Fake(), "", "base"))
        code, out = self.run_cmd(suite(case("a", OK)), "--baseline", b)
        self.assertEqual(code, 1)
        self.assertIn("0 fixed", out)
        with open(self.path("p.html")) as f:
            self.assertIn("left out of the comparison", f.read())
        self.assertEqual(self.run_cmd(suite(case("a", OK)), "--baseline", b, "--allow-changed")[0], 0)
        code, out = self.cli("history", b, self.path("p.json"))
        self.assertIn("1 edited, not compared", out)

    def test_judge_model_change_blocks_and_is_reported(self):
        class Live(Fake):
            def __init__(self, model, judge_model):
                super().__init__(judge=lambda: (judge_model == "lenient", ""))
                self.judge_model, self.judge_info = judge_model, providers.describe_judge(judge_model)

        def run(label, *extra):
            return self.cli("run", self.path("s.json", suite(case("a", JUDGE))), "--prompt", self.path("p.txt", "x"),
                            "--provider", "anthropic", "--out", self.dir, "--label", label, *extra)

        with mock.patch.object(cli, "AnthropicProvider", Live):
            run("before", "--judge-model", "strict")
            after = ["--judge-model", "lenient", "--baseline", self.path("before.json")]
            code, out = run("after", *after)
            self.assertEqual(code, 1)
            self.assertIn("strict → lenient", out)
            self.assertIn("0 fixed", out)
            with open(self.path("after.html")) as f:
                self.assertIn("The judge changed since before", f.read())
            self.assertIn("judge changed, 1 not compared",
                          self.cli("history", self.path("before.json"), self.path("after.json"))[1])
            self.assertEqual(run("after", *after, "--allow-judge-change")[0], 0)


if __name__ == "__main__":
    unittest.main()
