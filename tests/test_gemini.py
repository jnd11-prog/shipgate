"""Gemini provider against a faked REST API: no network, no key needed."""
import contextlib
import io
import json
import os
import socket
import tempfile
import unittest
import urllib.error
from unittest import mock

from shipgate import providers
from shipgate.cli import main
from shipgate.providers import GeminiProvider

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "support_bot")


def reply(text, **extra):
    return dict({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}, **extra)


class FakeAPI:
    """Stands in for urllib.request.urlopen. `script` is a list of replies or HTTP error codes."""

    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if item == "timeout":
            raise socket.timeout("The read operation timed out")
        if isinstance(item, int):
            raise urllib.error.HTTPError(req.full_url, item, "err", {}, io.BytesIO(b'{"error": "x"}'))
        return io.BytesIO(json.dumps(item).encode())


@mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
class GeminiTest(unittest.TestCase):
    def provider(self, api):
        p = GeminiProvider(model="m", judge_model="j")
        self.patch = mock.patch("urllib.request.urlopen", api)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        return p

    def test_request_shape_and_key_in_header(self):
        api = FakeAPI(reply("hi"))
        self.assertEqual(self.provider(api).generate({"input": "q"}, "sys"), "hi")
        req = api.requests[0]
        self.assertTrue(req.full_url.endswith("/models/m:generateContent"))
        self.assertNotIn("test-key", req.full_url)
        self.assertEqual(req.get_header("X-goog-api-key"), "test-key")
        body = json.loads(req.data)
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "sys")
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "q")

    def test_judge_uses_judge_model_and_fails_closed(self):
        api = FakeAPI(reply('{"pass": true, "reason": "ok"}'), reply("I think so"))
        p = self.provider(api)
        self.assertEqual(p.judge({"input": "q"}, "a", "r"), (True, "ok"))
        self.assertIn("/models/j:", api.requests[0].full_url)
        self.assertEqual(json.loads(api.requests[0].data)["generationConfig"]["responseMimeType"],
                         "application/json")
        self.assertFalse(p.judge({"input": "q"}, "a", "r")[0])
        self.assertEqual(p.judge_info, providers.describe_judge("j"))

    def test_refusals_and_thoughts(self):
        p = self.provider(FakeAPI({"promptFeedback": {"blockReason": "SAFETY"}}))
        self.assertEqual(p.generate({"input": "q"}, ""), "[REFUSED BY MODEL]")
        for data in ({"candidates": []}, {"candidates": [{"finishReason": "SAFETY"}]}):
            self.assertEqual(GeminiProvider._text(data), "[REFUSED BY MODEL]")
        thoughts = {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "A"}]}}]}
        self.assertEqual(GeminiProvider._text(thoughts), "A")

    @mock.patch("time.sleep")
    def test_retries_rate_limits_but_not_bad_requests(self, sleep):
        api = FakeAPI(429, 503, reply("ok"))
        self.assertEqual(self.provider(api).generate({"input": "q"}, ""), "ok")
        self.assertEqual((len(api.requests), sleep.call_count), (3, 2))
        api = FakeAPI("timeout", reply("ok"))
        with mock.patch("urllib.request.urlopen", api):
            self.assertEqual(GeminiProvider(model="m", judge_model="j").generate({"input": "q"}, ""), "ok")
        self.assertEqual(len(api.requests), 2)
        p = GeminiProvider(model="m", judge_model="j", retries=1)
        with mock.patch("urllib.request.urlopen", FakeAPI(400)), self.assertRaises(RuntimeError) as ctx:
            p.generate({"input": "q"}, "")
        self.assertIn("400", str(ctx.exception))
        self.assertNotIn("test-key", str(ctx.exception))

    def test_cli_live_run_with_cache(self):
        verdict = reply('{"pass": true, "reason": "ok"}')
        answers = {"refund-window": "30 days", "refund-accessories": "14 days", "plan-price": "$45"}

        def api(req, timeout=None):
            body = json.loads(req.data)
            if "generationConfig" in body:
                return io.BytesIO(json.dumps(verdict).encode())
            text = body["contents"][0]["parts"][0]["text"]
            case = next(c for c in suite["cases"] if c["input"] == text)
            return io.BytesIO(json.dumps(reply(answers.get(case["id"], "sorry"))).encode())

        with open(os.path.join(EX, "suite.json")) as f:
            suite = json.load(f)
        with tempfile.TemporaryDirectory() as out, mock.patch("urllib.request.urlopen", api):
            args = ["run", os.path.join(EX, "suite.json"), "--prompt", os.path.join(EX, "prompts", "v2.txt"),
                    "--provider", "gemini", "--out", out, "--label", "g"]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(args)
                main(args)  # second run is served from the cache
            with open(os.path.join(out, "g.json")) as f:
                run = json.load(f)
        self.assertEqual(run["provider"], "gemini:gemini-flash-latest")
        self.assertEqual(run["judge"]["model"], "gemini-flash-lite-latest")
        self.assertEqual(run["summary"]["errored"], [])
        self.assertEqual(run["cache"]["misses"], 0)
        self.assertIn("gemini:gemini-flash-latest", buf.getvalue())


class MissingKeyTest(unittest.TestCase):
    def test_missing_key_exits_2_before_any_call(self):
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        err = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as ctx:
            main(["run", os.path.join(EX, "suite.json"), "--prompt", os.path.join(EX, "prompts", "v2.txt"),
                  "--provider", "gemini"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("GEMINI_API_KEY", err.getvalue())


if __name__ == "__main__":
    unittest.main()
