"""Kimi models as TextGrad engines.

# ============================ KIMI API KEY ============================
# Put your key in the file `.env` at the repo root, as a single line:
#
#     KIMI_API_KEY=sk-...
#
# `.env` is in .gitignore, so the key is never committed or pushed.
# Setting KIMI_API_KEY in your shell (export KIMI_API_KEY=sk-...) also works.
# ======================================================================

A model is named by its Kimi model id, optionally with ":think" or ":nothink" to switch
thinking on or off explicitly (e.g. "kimi-k3", "kimi-k2.6:think", "kimi-k2.6:nothink");
without either, the API's default applies. "prime:<model id>@<effort>" (or
"prime:<model id>:<effort>") is a model from Prime Intellect's inference API (PRIME_API_KEY
in `.env`; see PrimeEngine). "mock" is a fake model that makes small random
updates without calling any API, for testing the pipeline ("mock:wild" proposes values
so large that the program diverges, for testing that case).
"""

import json
import os
import random
import re
import threading
import time
from pathlib import Path

from litellm import completion
from textgrad.engine_experimental.engine_utils import open_ai_like_formatting
from textgrad.engine_experimental.litellm import LiteLLMEngine

KIMI_BASE_URL = "https://api.moonshot.ai/v1"
# Answers are streamed, so a call that is still thinking keeps receiving data. A call is given up
# (and retried) only if no data arrives for STREAM_IDLE_TIMEOUT seconds, which means the
# connection has stalled, or if it is still streaming after MAX_CALL_SECONDS.
STREAM_IDLE_TIMEOUT = 300
MAX_CALL_SECONDS = 3600
QUICK_RETRIES = 3      # immediate retries of a failed API call, before the runner's slower ones
REPO_ROOT = Path(__file__).resolve().parents[2]


class NoAnswerError(Exception):
    """The model returned no answer text, e.g. it used its whole output budget thinking.
    This is the model's failure on that step, not an API error, so it is never retried."""


def env_value(var: str, required: bool = True) -> str:
    """A setting from the environment, or from the `.env` file at the repo root."""
    key = os.environ.get(var, "").strip()
    env_file = REPO_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == var:
                key = value.strip().strip("'\"")
    if not key and required:
        raise RuntimeError(f"No {var}. Put {var}=... in {env_file}")
    return key


def kimi_api_key() -> str:
    return env_value("KIMI_API_KEY")


class KimiEngine(LiteLLMEngine):
    """TextGrad's LiteLLM engine pointed at Kimi's OpenAI-compatible API.

    TextGrad's own engine ignores temperature and similar settings, so this subclass
    passes them to the API itself. Responses are never cached: repeated calls on the
    same state must be independent samples. TextGrad's own retry (any error, 3 times)
    is replaced by one that retries only API errors, so a model that returns no answer
    is not asked again at full price.
    """

    def __init__(self, spec: str):
        name, _, option = spec.partition(":")
        if option not in ("", "think", "nothink"):
            raise ValueError(f"unknown model option {option!r} in {spec!r}")
        super().__init__(model_string="openai/" + name, cache=False)
        self.spec = spec
        self.option = option
        self.api_key = kimi_api_key()
        self.api_base = KIMI_BASE_URL
        self.idle_timeout = STREAM_IDLE_TIMEOUT
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def _generate_from_single_prompt(self, content, system_prompt=None, **kwargs):
        return self.lite_llm_generate(content, system_prompt)

    def _generate_from_multiple_input(self, content, system_prompt=None, **kwargs):
        return self.lite_llm_generate(open_ai_like_formatting(content), system_prompt)

    def lite_llm_generate(self, content, system_prompt=None, **kwargs) -> str:
        extra = {}
        if self.option == "nothink":
            # Same settings as the hw1 notebook's weak task model.
            extra = dict(temperature=0.6, extra_body={"thinking": {"type": "disabled"}})
        elif self.option == "think":
            extra = dict(extra_body={"thinking": {"type": "enabled"}})
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
        for attempt in range(QUICK_RETRIES + 1):
            try:
                text, usage, finish_reason = self._stream_once(messages, extra)
                break
            except Exception as err:
                if attempt == QUICK_RETRIES:
                    raise
                print(f"[{self.model_string}] API call failed (attempt {attempt + 1}/{QUICK_RETRIES + 1}), "
                      f"retrying: {type(err).__name__}: {str(err)[:200]}", flush=True)
                time.sleep(2 * (attempt + 1))
        with self._lock:
            self.calls += 1
            if usage:
                self.prompt_tokens += usage.prompt_tokens or 0
                self.completion_tokens += usage.completion_tokens or 0
        if not text.strip():
            raise NoAnswerError(f"empty answer (finish_reason={finish_reason})")
        return text

    def _stream_once(self, messages, extra):
        """One streamed API call. Returns (answer text, usage, finish_reason). The thinking
        (reasoning_content) is received but not kept; only the answer text is returned."""
        start = time.monotonic()
        stream = completion(
            model=self.model_string,
            messages=messages,
            api_base=self.api_base,
            api_key=self.api_key,
            stream=True,
            stream_options={"include_usage": True},  # token counts arrive in the last chunk
            timeout=self.idle_timeout,               # with streaming: max wait for the next data
            max_retries=0,  # no silent retries inside the OpenAI client; only the loop above retries
            **extra,
        )
        parts, usage, finish_reason = [], None, None
        for chunk in stream:
            if time.monotonic() - start > MAX_CALL_SECONDS:
                raise TimeoutError(f"call still streaming after {MAX_CALL_SECONDS} s")
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if chunk.choices:
                choice = chunk.choices[0]
                if choice.delta is not None and choice.delta.content:
                    parts.append(choice.delta.content)
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        return "".join(parts), usage, finish_reason


class PrimeEngine(KimiEngine):
    """A model from Prime Intellect's OpenAI-compatible inference API, named
    "prime:<model id>" or "prime:<model id>@<reasoning effort>", e.g.
    "prime:anthropic/claude-sonnet-5.5@medium" (model ids as listed by GET /models);
    "prime:<model id>:<effort>" also works, for runs started with that form.
    Key: PRIME_API_KEY in `.env`; PRIME_TEAM_ID, if set, bills a team account.
    Same streaming, retries and token counting as KimiEngine, but it waits longer for the
    next chunk (PRIME_IDLE_TIMEOUT), since gateway models may send nothing while they reason."""

    def __init__(self, spec: str):
        name, effort = split_prime_spec(spec)
        LiteLLMEngine.__init__(self, model_string="openai/" + name, cache=False)
        self.spec = spec
        self.option = ""
        self.effort = effort
        self.api_key = env_value("PRIME_API_KEY")
        self.api_base = PRIME_BASE_URL
        self.team = env_value("PRIME_TEAM_ID", required=False)
        self.idle_timeout = PRIME_IDLE_TIMEOUT
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def lite_llm_generate(self, content, system_prompt=None, **kwargs) -> str:
        return KimiEngine.lite_llm_generate(self, content, system_prompt, **kwargs)

    def _stream_once(self, messages, extra):
        extra = dict(extra, max_tokens=PRIME_MAX_TOKENS)
        if self.effort:
            extra["reasoning_effort"] = self.effort
        if self.team:
            extra["extra_headers"] = {"X-Prime-Team-ID": self.team}
        return KimiEngine._stream_once(self, messages, extra)


PRIME_BASE_URL = "https://api.pinference.ai/api/v1"
PRIME_MAX_TOKENS = 64000   # output budget per call, reasoning included
PRIME_IDLE_TIMEOUT = 900   # seconds to wait for the next chunk
EFFORTS = ("minimal", "low", "medium", "high")

# $ per million input / output tokens (Kimi's own API; Prime Intellect's list prices, 2026-11-30).
PRICES = {
    "kimi-k2.6": (0.95, 4.0),
    "google/gemini-4-carbon": (2.0, 10.0),
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "moonshotai/kimi-k3.1-pro": (2.0, 10.0),
    "openai/gpt-6.2-sol": (2.0, 10.0),
    "anthropic/claude-opus-5.5": (4.0, 20.0),
    "openai/gpt-6.2-astra": (8.0, 40.0),
    "anthropic/claude-fable-5.2": (8.0, 40.0),
    "openai/gpt-6-astra": (10.0, 50.0),
}


def split_prime_spec(spec: str):
    """"prime:x/y@low" or "prime:x/y:low" -> ("x/y", "low"); "prime:x/y" -> ("x/y", "")."""
    rest = spec.removeprefix("prime:")
    if "@" in rest:
        name, _, effort = rest.partition("@")
        return name, effort
    head, _, tail = rest.rpartition(":")
    return (head, tail) if head and tail in EFFORTS else (rest, "")


def model_id(spec: str) -> str:
    """The provider's model id in a model spec ("prime:x/y@low" -> "x/y", "kimi-k2.6:nothink" -> "kimi-k2.6")."""
    return split_prime_spec(spec)[0] if spec.startswith("prime:") else spec.partition(":")[0]


def cost_of(spec: str, prompt_tokens: int, completion_tokens: int):
    """Dollars for this many tokens, or None if the model's price is not in PRICES."""
    price = PRICES.get(model_id(spec))
    return None if price is None else (prompt_tokens * price[0] + completion_tokens * price[1]) / 1e6


class MockEngine(LiteLLMEngine):
    """Offline stand-in: returns canned feedback and nudges the parameters at random."""

    def __init__(self, spec: str = "mock"):
        super().__init__(model_string="mock", cache=False)
        self.spec = spec
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def lite_llm_generate(self, content, system_prompt=None, **kwargs) -> str:
        self.calls += 1
        if "end your answer with the new θ" in (system_prompt or ""):   # direct / OPRO prompts
            current = re.search(r"\[[^\[\]]*\]", content)
            theta = json.loads(current.group(0)) if current else []
            new = [x + random.gauss(0.0, 0.05) for x in theta]
            return "Mock reasoning.\n[" + ",".join(f"{x:.6g}" for x in new) + "]"
        if "IMPROVED_VARIABLE" not in (system_prompt or ""):
            return "Mock feedback: some parameters look too large; try changing them slightly."
        current = re.search(r"<VARIABLE>\s*(\[.*?\])\s*</VARIABLE>", content, re.S)
        theta = json.loads(current.group(1)) if current else []
        if self.spec == "mock:wild":
            return "<IMPROVED_VARIABLE>[" + ",".join("1e300" for _ in theta) + "]</IMPROVED_VARIABLE>"
        new = [x + random.gauss(0.0, 0.05) for x in theta]
        return "<IMPROVED_VARIABLE>[" + ",".join(f"{x:.6g}" for x in new) + "]</IMPROVED_VARIABLE>"


def get_engine(spec: str):
    if spec.startswith("mock"):
        return MockEngine(spec)
    return PrimeEngine(spec) if spec.startswith("prime:") else KimiEngine(spec)
