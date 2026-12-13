"""LangChain provider gateway with real streaming timings and no model fallback."""

import json
import os
import time
import logging
from pydantic import ValidationError
from langchain_openai import ChatOpenAI
from openrouter_client import MODELS as ROUTER_MODELS, configured_keys, load_environment, parse_json

MODELS = (*ROUTER_MODELS, "openai/gpt-oss-120b", "gpt-4o-mini")


def strict_schema(schema):
    """Build the OpenAI strict subset; retain full validation locally."""
    if isinstance(schema, list):
        return [strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {key: strict_schema(value) for key, value in schema.items()
              if key not in {"default", "minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength"}}
    if result.get("type") == "object":
        result["additionalProperties"] = False
        result["required"] = list(result.get("properties", {}))
    return result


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
    return (
        (configured_keys() or [""])[0] if name == "openrouter" else os.getenv(name.upper() + "_API_KEY", "")
    )


def credentials(model, settings=None):
    if provider(model) != "openrouter":
        return [credential(model, settings)] if credential(model, settings) else []
    values = []
    if settings:
        for field in ("openrouter_api_key", "openrouter_api_key_backup", "openrouter_api_key_backup2"):
            secret = getattr(settings, field, None)
            if secret:
                values.append(secret.get_secret_value())
    load_environment()
    values.extend(configured_keys())
    return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))


class Gateway:
    def __init__(self, model, settings=None):
        self.model = model
        keys = credentials(model, settings)
        if not keys:
            raise ValueError("missing_" + provider(model) + "_key")
        kwargs = dict(
            model=model,
            temperature=getattr(settings, "temperature", 0),
            timeout=getattr(settings, "request_timeout", 120),
            max_retries=2,
            max_tokens=3500,
        )
        if provider(model) == "groq":
            from langchain_groq import ChatGroq

            self.clients = [ChatGroq(**kwargs, api_key=keys[0])]
        else:
            if provider(model) == "openrouter":
                kwargs["base_url"] = "https://openrouter.ai/api/v1"
            self.clients = [ChatOpenAI(**kwargs, api_key=key, stream_usage=True) for key in keys]
        self.client = self.clients[0]
        self.measurements = []
        self.last = {}

    def complete(self, model, messages, *, schema=None, max_tokens=3500):
        if model != self.model:
            raise ValueError("Gateway model mismatch")
        messages = list(messages)
        if schema:
            messages.insert(
                0, {"role": "system", "content": "Return only JSON matching: " + json.dumps(schema)}
            )
        start = time.perf_counter()
        first_event = first_content = None
        combined = None
        errors = []
        try:
            for key_slot, client in enumerate(getattr(self, "clients", [self.client])):
                try:
                    first_event = first_content = None
                    combined = None
                    options = {"max_tokens": max_tokens}
                    if schema and model == "gpt-4o-mini":
                        options["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": "research_response", "strict": True,
                                            "schema": strict_schema(schema)},
                        }
                    for chunk in client.stream(messages, **options):
                        elapsed = time.perf_counter() - start
                        if first_event is None:
                            first_event = elapsed
                        if isinstance(chunk.content, str) and chunk.content and first_content is None:
                            first_content = elapsed
                        combined = chunk if combined is None else combined + chunk
                    if (
                        combined is None
                        or not isinstance(combined.content, str)
                        or not combined.content.strip()
                    ):
                        raise ValueError("empty_model_output")
                    break
                except Exception as exc:
                    errors.append(exc)
                    clients = getattr(self, "clients", [self.client])
                    if provider(model) != "openrouter" or key_slot == len(clients) - 1:
                        raise
            self.client = client
            duration = time.perf_counter() - start
            if combined.response_metadata.get("finish_reason") == "length":
                raise ValueError("output_truncated")
            usage = combined.usage_metadata or {}
            self.last = {
                "latency_seconds": duration,
                "tfr_seconds": first_event,
                "ttft_seconds": first_content,
                "usage": usage,
                "output_tokens_per_second": usage.get("output_tokens", 0) / duration
                if usage.get("output_tokens")
                else None,
                "status": "complete",
                "key_slot": key_slot + 1,
            }
            self.measurements.append(self.last.copy())
            return {"text": combined.content, **self.last}
        except Exception:
            self.last = {"latency_seconds": time.perf_counter() - start, "status": "failed"}
            self.measurements.append(self.last.copy())
            if errors:
                raise errors[-1]
            raise

    def ask(self, schema, instruction, payload):
        from llm import POLICY

        messages = [
            {"role": "system", "content": POLICY + "\n" + instruction},
            {"role": "user", "content": json.dumps(payload, default=str)},
        ]
        last_error = None
        for attempt in range(3):
            try:
                result = self.complete(self.model, messages, schema=schema.model_json_schema())
                return schema.model_validate(parse_json(result["text"]))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                details = ([{"loc": list(e["loc"]), "type": e["type"]}
                            for e in exc.errors(include_input=False, include_url=False)]
                           if isinstance(exc, ValidationError) else [{"type": type(exc).__name__}])
                logging.getLogger(__name__).warning("Structured response rejected: schema=%s attempt=%s errors=%s",
                                                  schema.__name__, attempt + 1, json.dumps(details))
                if attempt == 2:
                    break
                # Return only field paths and error types; never echo model output or evidence.
                errors = exc.errors() if isinstance(exc, ValidationError) else [{"type": type(exc).__name__}]
                summary = [
                    {"loc": list(e.get("loc", ())), "type": e.get("type", "invalid_output")} for e in errors
                ]
                messages.append(
                    {"role": "assistant", "content": "The prior response did not match the required schema."}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": "Correct the response using this validation feedback: "
                        + json.dumps(summary),
                    }
                )
        raise ValueError("structured_output_validation_failed:" + type(last_error).__name__) from None
