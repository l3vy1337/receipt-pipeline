from __future__ import annotations

import os
import time
from dataclasses import dataclass

from openai import BadRequestError, OpenAI

from .common import load_config


@dataclass
class LLMResponse:
    text: str
    model: str
    backend: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        ex = self.cfg["extract"]
        self.backend = ex["backend"]
        b = ex[self.backend]
        self.model = b["model"]
        self.temperature = ex.get("temperature", 0.0)
        if self.backend == "ollama":
            api_key = "ollama"
        else:
            api_key = os.getenv(b.get("api_key_env", "LLM_API_KEY"))
            if not api_key:
                raise RuntimeError(f"set {b.get('api_key_env', 'LLM_API_KEY')} in .env for the api backend")
        self.client = OpenAI(base_url=b["base_url"], api_key=api_key, timeout=ex.get("timeout_s", 120))
        self._schema_ok = True

    def chat(self, messages: list[dict], schema: dict | None = None) -> LLMResponse:
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature)
        if schema is not None and self._schema_ok:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": schema},
            }
        elif schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            if schema is None or not self._schema_ok:
                raise
            # backend without structured output support
            self._schema_ok = False
            return self.chat(messages, schema)
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=self.model,
            backend=self.backend,
            seconds=round(time.perf_counter() - t0, 3),
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
