"""One gateway for every model call: schema-checked JSON, pacing, retries, cache and honest accounting.

Every HTTP attempt counts as a model call, including failures. Cache hits are counted separately.
A model is never silently swapped for another: that would break matched comparisons.
"""
from __future__ import annotations
import hashlib, json, os, re, sqlite3, threading, time, urllib.error, urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LLMError(Exception): ...
class QuotaExhausted(LLMError): ...
class BudgetExceeded(LLMError): ...


@dataclass(frozen=True)
class ModelConfig:
    provider: str = field(default_factory=lambda: os.environ.get("VAIDH_PROVIDER", "gemini"))
    model: str = field(default_factory=lambda: os.environ.get("VAIDH_MODEL", "gemini-3.5-flash-lite"))  # one model per comparison, set explicitly
    temperature: float = 0.0
    max_output: int = 4096
    thinking: str | None = None
    rpm: int = 10


@dataclass
class Usage:
    model_calls: int = 0
    cache_hits: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    peak_context_tokens: int = 0
    wait_seconds: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def public(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "lock"}


def _env(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    p = ROOT / ".env"
    for line in p.read_text().splitlines() if p.exists() else []:
        k, _, v = line.partition("=")
        if k.strip() == name:
            return v.strip().strip("\"'")
    return ""


class _Shared:
    """Cross-process pacing and cache, because the benchmark runs each case in its own process."""
    def __init__(self):
        (ROOT / "runs").mkdir(exist_ok=True)
        self.c = sqlite3.connect(ROOT / "runs" / "llm.db", isolation_level=None, timeout=60, check_same_thread=False)
        self.lock = threading.Lock()
        self.c.execute("PRAGMA journal_mode=WAL")
        self.c.execute("CREATE TABLE IF NOT EXISTS pace(model TEXT PRIMARY KEY, next REAL)")
        self.c.execute("CREATE TABLE IF NOT EXISTS cache(k TEXT PRIMARY KEY, v TEXT)")

    def slot(self, model: str, rpm: int) -> float:
        with self.lock:
            self.c.execute("BEGIN IMMEDIATE")
            r, now = self.c.execute("SELECT next FROM pace WHERE model=?", (model,)).fetchone(), time.time()
            at = max(now, r[0] if r else 0)
            self.c.execute("INSERT OR REPLACE INTO pace VALUES(?,?)", (model, at + 60 / rpm))
            self.c.execute("COMMIT")
        return max(0.0, at - now)

    def get(self, k):
        with self.lock:
            r = self.c.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k, v):
        with self.lock:
            self.c.execute("INSERT OR REPLACE INTO cache VALUES(?,?)", (k, json.dumps(v)))


_shared = None


def check(value, schema: dict, path="$"):
    """Small JSON-schema subset. Returns the first problem, or None."""
    t = schema.get("type")
    py = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}.get(t)
    if value is None and schema.get("nullable"):
        return None
    if py and (not isinstance(value, py) or (t in ("integer", "number") and isinstance(value, bool))):
        return f"{path} should be {t}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path} must be one of {schema['enum']}"
    if t == "object":
        for k in schema.get("required", []):
            if k not in value:
                return f"{path}.{k} is missing"
        for k, s in schema.get("properties", {}).items():
            if k in value and (e := check(value[k], s, f"{path}.{k}")):
                return e
    if t == "array":
        if len(value) < schema.get("minItems", 0):
            return f"{path} needs at least {schema['minItems']} item(s)"
        for i, v in enumerate(value):
            if e := check(v, schema.get("items", {}), f"{path}[{i}]"):
                return e
    return None


class LLM:
    def __init__(self, cfg: ModelConfig = ModelConfig(), max_calls: int | None = None, cache: bool | None = None, log=None, trial: int = 1):
        global _shared
        _shared = _shared or _Shared()
        self.cfg, self.max_calls, self.log, self.trial = cfg, max_calls, log, trial
        self.cache = cache if cache is not None else os.environ.get("VAIDH_CACHE", "on") != "off"
        self.usage = Usage()

    def remaining(self):
        return None if self.max_calls is None else self.max_calls - self.usage.model_calls

    def json(self, system: str, user: str, schema: dict, purpose: str) -> dict:
        key = hashlib.sha256(json.dumps([self.cfg.__dict__ | {"rpm": 0}, system, user, schema, self.trial], sort_keys=True).encode()).hexdigest()
        if self.cache and (hit := _shared.get(key)):
            with self.usage.lock:
                self.usage.cache_hits += 1
            self._log(purpose, "cache_hit", system, user, hit["out"], hit["tin"], hit["tout"], 0)
            return hit["out"]
        problem, prompt = None, user
        for _ in range(3):
            if problem:
                prompt = f"{user}\n\nYour previous reply was rejected: {problem}. Return only corrected JSON."
            text, tin, tout, secs = self._send(system, prompt, schema, purpose)
            try:
                out = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M))
                problem = check(out, schema)
            except json.JSONDecodeError as e:
                out, problem = None, f"invalid JSON ({e.msg})"
            self._log(purpose, "invalid" if problem else "ok", system, prompt, out if out is not None else text[:500], tin, tout, secs)
            if not problem:
                if self.cache:
                    _shared.put(key, {"out": out, "tin": tin, "tout": tout})
                return out
        raise LLMError(f"{purpose}: {problem}")

    def _log(self, purpose, status, system, user, output, tin, tout, secs):
        if self.log:
            self.log("model", purpose=purpose, status=status, model=self.cfg.model, prompt_sha256=hashlib.sha256((system + user).encode()).hexdigest(),
                     system=system, input=user, output=output, input_tokens=tin, output_tokens=tout, seconds=round(secs, 3))

    def _send(self, system, user, schema, purpose):
        for attempt in range(6):
            with self.usage.lock:
                if self.max_calls is not None and self.usage.model_calls >= self.max_calls:
                    raise BudgetExceeded(f"model-call limit {self.max_calls} reached")
                self.usage.model_calls += 1
            wait = _shared.slot(self.cfg.model, float(os.environ.get("VAIDH_RPM") or self.cfg.rpm))
            time.sleep(wait)
            t = time.time()
            try:
                text, tin, tout = {"gemini": self._gemini, "groq": self._groq, "ollama": self._ollama}[self.cfg.provider](system, user, schema)
                with self.usage.lock:
                    u = self.usage
                    u.input_tokens += tin; u.output_tokens += tout; u.wait_seconds += wait
                    u.peak_context_tokens = max(u.peak_context_tokens, tin)
                return text, tin, tout, time.time() - t
            except urllib.error.HTTPError as e:
                body, code = e.read().decode(errors="replace"), e.code
                if code == 400 and re.search("json_validate_failed|tool_use_failed", body):  # Groq refuses a malformed reply itself: count it as a bad reply, so the normal retry applies
                    return json.loads(body)["error"].get("failed_generation") or "", 0, 0, time.time() - t
                daily = code == 429 and re.search(r"PerDay|per day|\(RPD\)|\(TPD\)", body)
                m = re.search(r'retryDelay": "([\d.]+)s|try again in ([\d.]+)s', body)
                delay = float(next((g for g in m.groups() if g), 5)) if m else 2 ** attempt
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                body, code, daily, delay = "", type(e).__name__, False, 2 ** attempt
            with self.usage.lock:
                self.usage.failed_calls += 1
            self._log(purpose, f"error:{code}", "", "", body[:300], 0, 0, time.time() - t)
            if daily:
                raise QuotaExhausted(f"{self.cfg.model}: daily quota reached")
            if isinstance(code, int) and code not in (408, 429, 500, 502, 503, 504):
                raise LLMError(f"{self.cfg.model}: HTTP {code}")
            time.sleep(min(delay, 60))
        raise LLMError(f"{self.cfg.model}: retries exhausted")

    @staticmethod
    def _post(url, headers, body, timeout=90):
        r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "python-client/1.0", **headers})
        with urllib.request.urlopen(r, timeout=timeout) as x:
            return json.load(x)

    def _gemini(self, system, user, schema):
        g = {"temperature": self.cfg.temperature, "maxOutputTokens": self.cfg.max_output, "responseMimeType": "application/json", "responseJsonSchema": _strict(schema)}
        if self.cfg.thinking:
            g["thinkingConfig"] = {"thinkingLevel": self.cfg.thinking}
        d = self._post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.cfg.model}:generateContent", {"x-goog-api-key": _env("GEMINI_API_KEY")},
                       {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": g})
        u = d.get("usageMetadata", {})
        parts = (d.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)

    def _groq(self, system, user, schema):
        if os.environ.get("VAIDH_PROVIDER") == "groq":  # as the agent model (not as judge): this model otherwise drifts into its native tool format
            system += "\nNo built-in tools or functions exist here. Never make a native tool call. Write your whole reply as one plain JSON object."
        d = self._post("https://api.groq.com/openai/v1/chat/completions", {"Authorization": "Bearer " + _env("GROQ_API_KEY")},
                       {"model": self.cfg.model, "temperature": self.cfg.temperature, "max_tokens": self.cfg.max_output, "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": system + "\nReply with JSON matching this schema: " + json.dumps(schema)}, {"role": "user", "content": user}]})
        return d["choices"][0]["message"]["content"] or "", d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]

    def _ollama(self, system, user, schema):
        d = self._post("http://localhost:11434/api/chat", {}, {"model": self.cfg.model, "stream": False, "think": False, "format": schema,
                       "options": {"temperature": self.cfg.temperature, "num_ctx": 8192}, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, 170)
        return d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0)


def _strict(s: dict) -> dict:
    """Translate the 'nullable' shorthand to standard JSON Schema."""
    o = {k: v for k, v in s.items() if k != "nullable"}
    if "properties" in o:
        o["properties"] = {k: _strict(v) for k, v in o["properties"].items()}
    if "items" in o:
        o["items"] = _strict(o["items"])
    if s.get("nullable"):
        o["type"] = [s["type"], "null"]
    return o
