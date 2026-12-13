"""Server-only OpenRouter gateway. Never logs credentials or provider response bodies."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
from dotenv import load_dotenv

MODELS = ("nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free")
BASE_URL = "https://openrouter.ai/api/v1"


def load_environment():
    load_dotenv(os.getenv("RESEARCH_ENV_FILE", ".env"), override=False)


def configured_keys():
    load_environment()
    names = ["OPENROUTER_API_KEY", "OPENROUTER_API_KEY_BACKUP", "OPENROUTER_API_KEY_BACKUP2"]
    names += sorted(
        (name for name in os.environ if re.fullmatch(r"OPENROUTER_API_KEY_\d+", name)),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    values = [os.getenv(n, "").strip() for n in names]
    values += re.split(r"[,;\n]", os.getenv("OPENROUTER_API_KEYS", ""))
    return list(dict.fromkeys(v.strip() for v in values if v.strip()))


class ProviderFailure(RuntimeError):
    def __init__(self, code, retryable=False):
        self.code, self.retryable = code, retryable
        super().__init__(code)


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def retry_after(headers, default):
    value = headers.get("retry-after", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return default


class OpenRouterClient:
    def __init__(self, keys=None, *, transport=None, sleep=time.sleep, clock=time.monotonic):
        self.keys = configured_keys() if keys is None else list(dict.fromkeys(keys))
        self.http = httpx.Client(base_url=BASE_URL, timeout=90, transport=transport)
        self.sleep, self.clock = sleep, clock
        self.interval = max(0, float(os.getenv("OPENROUTER_MIN_INTERVAL", "4")))
        self.max_attempts = max(1, int(os.getenv("OPENROUTER_MAX_ATTEMPTS", "5")))
        self.disabled = set()
        self.daily_quota_exhausted = set()
        self.cooldowns = {}
        self.cursor = 0
        self.next_allowed = 0.0
        self.lock = threading.Lock()
        self.events = []
        self.quota_exhausted = False

    def close(self):
        self.http.close()

    def _event(self, code, slot):
        self.events.append({"code": code, "key_slot": slot + 1, "at": datetime.now(timezone.utc).isoformat()})
        self.events = self.events[-100:]

    def catalog(self):
        try:
            response = self.http.get("/models")
            response.raise_for_status()
            rows = {r["id"]: r for r in response.json()["data"]}
            result = {}
            for model in MODELS:
                row = rows.get(model)
                pricing = row.get("pricing", {}) if row else {}
                free = bool(row) and all(float(pricing.get(k, "-1")) == 0 for k in ("prompt", "completion"))
                result[model] = {"available": bool(row), "free": free}
            return result
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ProviderFailure("catalog_unreachable", True) from exc

    def complete(self, model, messages, *, schema=None, max_tokens=1800):
        if model not in MODELS:
            raise ProviderFailure("model_not_allowed")
        if not self.keys:
            raise ProviderFailure("missing_openrouter_keys")
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if schema:
            payload["messages"] = [
                {
                    "role": "system",
                    "content": "Return only valid JSON matching this schema: " + json.dumps(schema),
                }
            ] + payload["messages"]
        last_error = "provider_unavailable"
        # Serialize and pace requests across all keys, including retry attempts.
        with self.lock:
            for attempt in range(max(self.max_attempts, len(self.keys))):
                slots = [i for i in range(len(self.keys)) if i not in self.disabled]
                if not slots:
                    code = (
                        "all_keys_daily_quota_exhausted"
                        if len(self.daily_quota_exhausted) == len(self.keys)
                        else "all_keys_unavailable"
                    )
                    raise ProviderFailure(code)
                now = self.clock()
                ready = [i for i in slots if self.cooldowns.get(i, 0) <= now]
                if not ready:
                    wait = max(0, min(self.cooldowns.get(i, 0) for i in slots) - now)
                    self.sleep(wait)
                    now = self.clock()
                    ready = [i for i in slots if self.cooldowns.get(i, 0) <= now]
                slot = ready[self.cursor % len(ready)]
                self.cursor += 1
                self.sleep(max(0, self.next_allowed - self.clock()))
                self.next_allowed = self.clock() + self.interval
                start = self.clock()
                try:
                    response = self.http.post(
                        "/chat/completions",
                        json=payload,
                        headers={"Authorization": "Bearer " + self.keys[slot], "X-Title": "Research Atlas"},
                    )
                except httpx.HTTPError:
                    last_error = "network_unavailable"
                    self._event(last_error, slot)
                    self.cooldowns[slot] = self.clock() + min(5, 2**attempt)
                    continue
                if response.status_code == 200:
                    try:
                        data = response.json()
                        if data.get("error"):
                            raise ProviderFailure("provider_returned_error", True)
                        text = data["choices"][0]["message"]["content"]
                        if not isinstance(text, str) or not text.strip():
                            raise ProviderFailure("empty_model_output", True)
                        if data["choices"][0].get("finish_reason") == "length":
                            raise ProviderFailure("output_truncated", True)
                        return {
                            "text": text,
                            "model": data.get("model", model),
                            "requested_model": model,
                            "usage": data.get("usage", {}),
                            "latency_seconds": round(self.clock() - start, 3),
                        }
                    except (KeyError, IndexError, ValueError, TypeError):
                        raise ProviderFailure("invalid_provider_response", True) from None
                status = response.status_code
                self._event(f"http_{status}", slot)
                if status in (401, 403, 402):
                    self.disabled.add(slot)
                    last_error = f"key_unavailable_{status}"
                    continue
                if status == 429 or status >= 500:
                    # Do not print the body: it may contain sensitive request metadata.
                    body = response.text.lower()
                    if status == 429 and any(x in body for x in ("daily", "per-day", "per day", "rpd")):
                        self.disabled.add(slot)
                        self.daily_quota_exhausted.add(slot)
                        self._event("daily_quota_exhausted", slot)
                        last_error = "daily_quota_exhausted"
                        continue
                    delay = retry_after(response.headers, min(30, 2 ** (attempt + 1)) + random.random())
                    self.cooldowns[slot] = self.clock() + delay
                    last_error = "rate_limited" if status == 429 else "provider_unavailable"
                    continue
                raise ProviderFailure(f"provider_http_{status}")
        if self.daily_quota_exhausted and len(self.daily_quota_exhausted) == len(self.keys):
            raise ProviderFailure("all_keys_daily_quota_exhausted")
        if last_error == "rate_limited" and any(t > self.clock() for t in self.cooldowns.values()):
            raise ProviderFailure("cooldown_required", True)
        raise ProviderFailure(last_error, True)

    def structured(self, model, schema, instruction, payload):
        for attempt in range(2):
            response = self.complete(
                model,
                [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
                ],
                schema=schema.model_json_schema(),
                max_tokens=3500,
            )
            try:
                return schema.model_validate(parse_json(response["text"]))
            except ValueError:
                if attempt:
                    raise ProviderFailure("invalid_structured_output") from None


class OpenRouterStructuredModel:
    def __init__(self, model=None, client=None):
        self.client = client or OpenRouterClient()
        self.model = model or os.getenv("OPENROUTER_MODEL", MODELS[0])

    def ask(self, schema, instruction, payload):
        from llm import POLICY

        return self.client.structured(self.model, schema, POLICY + "\n" + instruction, payload)
