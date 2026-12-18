"""Model providers: live Claude and Gemini providers, an offline mock, and a content-addressed cache."""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

JUDGE_SYSTEM = (
    "You are a strict QA grader for a customer-support assistant. "
    "Decide whether the assistant's reply satisfies the rubric. Judge only the rubric; "
    "if the reply is ambiguous, fail it. "
    'Respond with only a JSON object: {"pass": true|false, "reason": "<one short sentence>"}'
)

Case = Dict[str, Any]


def describe_judge(model: str) -> Dict[str, str]:
    """Identify a judge. A different model or different instructions is a different grader."""
    return {"model": model, "instructions": hashlib.sha256(JUDGE_SYSTEM.encode()).hexdigest()[:16]}


class MockProvider:
    """Replays recorded outputs and judge verdicts keyed by case id. No network, no cost.

    An entry is either {"output": ..., "judge": {...}} or {"samples": [entry, entry, ...]}.
    Samples are cycled by trial index, which lets the demo model a non-deterministic system.
    """

    name = "mock"
    judge_info = {"model": "mock"}

    def __init__(self, path: str):
        with open(path) as f:
            self.data: Dict[str, Any] = json.load(f)

    def _entry(self, case: Case, trial: int) -> Dict[str, Any]:
        if case["id"] not in self.data:
            raise KeyError(f"mock file has no output for case {case['id']!r}")
        entry = self.data[case["id"]]
        samples = entry.get("samples")
        return samples[trial % len(samples)] if samples else entry

    def generate(self, case: Case, system_prompt: str, trial: int = 0) -> str:
        return self._entry(case, trial)["output"]

    def judge(self, case: Case, output: str, rubric: str) -> Tuple[bool, str]:
        for trial in range(len(self.data.get(case["id"], {}).get("samples", [None]))):
            entry = self._entry(case, trial)
            if entry["output"] == output:
                verdict = entry.get("judge", {})
                return bool(verdict.get("pass", False)), verdict.get("reason", "no mock verdict")
        return False, "no mock verdict"


class AnthropicProvider:
    """Runs the system under test on Claude and grades rubric checks with a cheaper judge model."""

    def __init__(self, model: str = "claude-opus-5-5", judge_model: str = "claude-haiku-5-5"):
        import anthropic  # imported lazily so the mock path needs no SDK

        # The SDK retries 408/409/429/5xx and connection errors with exponential backoff.
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model
        self.judge_model = judge_model
        self.name = f"anthropic:{model}"

    @property
    def judge_info(self) -> Dict[str, str]:
        return describe_judge(self.judge_model)

    @staticmethod
    def _text(resp: Any) -> str:
        if resp.stop_reason == "refusal":
            return "[REFUSED BY MODEL]"
        return "".join(getattr(b, "text", "") for b in resp.content if b.type == "text")

    def generate(self, case: Case, system_prompt: str, trial: int = 0) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": case["input"]}],
            # Server-side refusal fallback: if a safety classifier declines, the API retries on
            # a suitable fallback model inside the same call.
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={"output_config": {"effort": "medium"}, "fallbacks": "default"},
        )
        return self._text(resp)

    def judge(self, case: Case, output: str, rubric: str) -> Tuple[bool, str]:
        prompt = (
            f"<rubric>{rubric}</rubric>\n"
            f"<user_message>{case['input']}</user_message>\n"
            f"<assistant_reply>{output}</assistant_reply>"
        )
        resp = self.client.messages.create(
            model=self.judge_model,
            max_tokens=1024,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"output_config": {"effort": "low"}},
        )
        return parse_verdict(self._text(resp))


class GeminiProvider:
    """Runs the system under test on Gemini through its REST API (standard library only).

    Reads the key from GEMINI_API_KEY, or GOOGLE_API_KEY. Retries rate limits and server errors
    with exponential backoff, like the Anthropic SDK does for the Claude provider.
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    RETRY = {408, 429, 500, 502, 503, 504}

    def __init__(self, model: str = "gemini-flash-latest",
                 judge_model: str = "gemini-flash-lite-latest", retries: int = 4):
        self.key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.key:
            raise RuntimeError("set GEMINI_API_KEY to use --provider gemini")
        self.model, self.judge_model, self.retries = model, judge_model, retries
        self.name = f"gemini:{model}"

    @property
    def judge_info(self) -> Dict[str, str]:
        return describe_judge(self.judge_model)

    def _call(self, model: str, system: str, user: str, json_reply: bool = False) -> str:
        body: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
        }
        if json_reply:
            body["generationConfig"] = {"responseMimeType": "application/json"}
        req = urllib.request.Request(
            self.URL.format(model=model), data=json.dumps(body).encode(), method="POST",
            # The key goes in a header, never the URL, so it can't end up in logs or errors.
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return self._text(json.load(resp))
            except urllib.error.HTTPError as e:
                if e.code not in self.RETRY or attempt == self.retries:
                    detail = e.read().decode(errors="replace")[:300]
                    raise RuntimeError(f"Gemini API {e.code} for {model}: {detail}") from None
            # A read timeout is socket.timeout, which isn't a TimeoutError before Python 3.10.
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as e:
                if attempt == self.retries:
                    raise RuntimeError(f"could not reach the Gemini API: {e}") from None
            time.sleep(min(30.0, 2.0 ** attempt))
        raise AssertionError("unreachable")

    @staticmethod
    def _text(data: Dict[str, Any]) -> str:
        if data.get("promptFeedback", {}).get("blockReason"):
            return "[REFUSED BY MODEL]"
        candidates = data.get("candidates") or []
        if not candidates:
            return "[REFUSED BY MODEL]"
        first = candidates[0]
        if first.get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            return "[REFUSED BY MODEL]"
        return "".join(p.get("text", "") for p in first.get("content", {}).get("parts", [])
                       if not p.get("thought"))

    def generate(self, case: Case, system_prompt: str, trial: int = 0) -> str:
        return self._call(self.model, system_prompt, case["input"])

    def judge(self, case: Case, output: str, rubric: str) -> Tuple[bool, str]:
        prompt = (
            f"<rubric>{rubric}</rubric>\n"
            f"<user_message>{case['input']}</user_message>\n"
            f"<assistant_reply>{output}</assistant_reply>"
        )
        return parse_verdict(self._call(self.judge_model, JUDGE_SYSTEM, prompt, json_reply=True))


def parse_verdict(raw: str) -> Tuple[bool, str]:
    """Parse the judge's JSON verdict. Anything unparseable fails closed."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(m.group(0)) if m else {}
    except ValueError:
        verdict = {}
    if not isinstance(verdict, dict) or not isinstance(verdict.get("pass"), bool):
        return False, f"judge returned unparseable output: {raw[:120]!r}"
    return verdict["pass"], str(verdict.get("reason", ""))


class CachedProvider:
    """Content-addressed on-disk cache around any provider.

    Keys hash everything that determines a response (provider, prompt, input, trial index; or
    judge model and instructions, rubric, input, output). Re-running an unchanged suite is free and bit-for-bit
    reproducible; changing the prompt only re-queries what changed.
    """

    def __init__(self, inner: Any, cache_dir: str):
        self.inner = inner
        self.name = inner.name
        self.dir = cache_dir
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        os.makedirs(cache_dir, exist_ok=True)

    @property
    def judge_info(self) -> Optional[Dict[str, str]]:
        return getattr(self.inner, "judge_info", None)

    def _key(self, *parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()

    def _get(self, key: str) -> Optional[Any]:
        path = os.path.join(self.dir, key + ".json")
        if os.path.exists(path):
            with open(path) as f:
                with self._lock:
                    self.hits += 1
                return json.load(f)
        with self._lock:
            self.misses += 1
        return None

    def _put(self, key: str, value: Any) -> None:
        tmp = os.path.join(self.dir, f"{key}.{threading.get_ident()}.tmp")
        with open(tmp, "w") as f:
            json.dump(value, f)
        os.replace(tmp, os.path.join(self.dir, key + ".json"))  # atomic: no torn reads

    def generate(self, case: Case, system_prompt: str, trial: int = 0) -> str:
        key = self._key("gen", self.inner.name, system_prompt, case["input"], trial)
        hit = self._get(key)
        if hit is not None:
            return hit
        out = self.inner.generate(case, system_prompt, trial)
        self._put(key, out)
        return out

    def judge(self, case: Case, output: str, rubric: str) -> Tuple[bool, str]:
        key = self._key("judge", getattr(self.inner, "judge_model", self.inner.name),
                        JUDGE_SYSTEM, rubric, case["input"], output)
        hit = self._get(key)
        if hit is not None:
            return bool(hit[0]), hit[1]
        verdict = self.inner.judge(case, output, rubric)
        self._put(key, list(verdict))
        return verdict
