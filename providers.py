"""LangChain provider gateway with real streaming timings and no model fallback."""
import json
import os
import time
from pydantic import ValidationError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openrouter_client import MODELS as ROUTER_MODELS, configured_keys, load_environment, parse_json

MODELS = (*ROUTER_MODELS, "openai/gpt-oss-120b", "gpt-4o-mini")

def provider(model):
    if model not in MODELS:
        raise ValueError("Unknown configured model")
    return "openrouter" if model in ROUTER_MODELS else "groq" if model == MODELS[2] else "openai"

def selected_model(settings):
    return getattr(settings, settings.llm_provider + "_model")

def credential(model, settings=None):
    name = provider(model)
    value = getattr(settings, name + "_api_key", None) if settings else None
    if value:
        return value.get_secret_value()
    load_environment()
    return (configured_keys() or [""])[0] if name == "openrouter" else os.getenv(name.upper() + "_API_KEY", "")

class Gateway:
    def __init__(self, model, settings=None):
        self.model = model
        key = credential(model, settings)
        if not key:
            raise ValueError("missing_" + provider(model) + "_key")
        kwargs = dict(model=model, api_key=key, temperature=0, timeout=120, max_retries=0, max_tokens=3500)
        if provider(model) == "groq":
            from langchain_groq import ChatGroq
            self.client = ChatGroq(**kwargs)
        else:
            if provider(model) == "openrouter":
                kwargs["base_url"] = "https://openrouter.ai/api/v1"
            self.client = ChatOpenAI(**kwargs, stream_usage=True)
        self.measurements = []
        self.last = {}

    def complete(self, model, messages, *, schema=None, max_tokens=3500):
        if model != self.model:
            raise ValueError("Gateway model mismatch")
        messages = list(messages)
        if schema:
            messages.insert(0, {"role": "system", "content": "Return only JSON matching: " + json.dumps(schema)})
        start = time.perf_counter()
        first_event = first_content = None
        combined = None
        try:
            for chunk in self.client.stream(messages, max_tokens=max_tokens):
                elapsed = time.perf_counter() - start
                if first_event is None:
                    first_event = elapsed
                if isinstance(chunk.content, str) and chunk.content and first_content is None:
                    first_content = elapsed
                combined = chunk if combined is None else combined + chunk
            duration = time.perf_counter() - start
            if combined is None or not isinstance(combined.content, str) or not combined.content.strip():
                raise ValueError("empty_model_output")
            if combined.response_metadata.get("finish_reason") == "length":
                raise ValueError("output_truncated")
            usage = combined.usage_metadata or {}
            self.last = {"latency_seconds": duration, "tfr_seconds": first_event,
                "ttft_seconds": first_content, "usage": usage,
                "output_tokens_per_second": usage.get("output_tokens", 0) / duration if usage.get("output_tokens") else None,
                "status": "complete"}
            self.measurements.append(self.last.copy())
            return {"text": combined.content, **self.last}
        except Exception:
            self.last = {"latency_seconds": time.perf_counter() - start, "status": "failed"}
            self.measurements.append(self.last.copy())
            raise

    def ask(self, schema, instruction, payload):
        from llm import POLICY
        messages = [{"role": "system", "content": POLICY + "\n" + instruction},
                    {"role": "user", "content": json.dumps(payload, default=str)}]
        last_error = None
        for attempt in range(3):
            try:
                result = self.complete(self.model, messages, schema=schema.model_json_schema())
                return schema.model_validate(parse_json(result["text"]))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == 2:
                    break
                # Return only field paths and error types; never echo model output or evidence.
                errors = exc.errors() if isinstance(exc, ValidationError) else [{"type": type(exc).__name__}]
                summary = [{"loc": list(e.get("loc", ())), "type": e.get("type", "invalid_output")}
                           for e in errors]
                messages.append({"role": "assistant", "content": "The prior response did not match the required schema."})
                messages.append({"role": "user", "content": "Correct the response using this validation feedback: " + json.dumps(summary)})
        raise ValueError("structured_output_validation_failed:" + type(last_error).__name__) from None
