"""LLM client with retries, token tracking, and offline fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config import get_settings
from logging_utils import setup_logging

logger = setup_logging("llm.client")


@dataclass
class LLMResponse:
    """Normalized LLM response payload."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    offline: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """OpenAI chat client with retry and offline mode."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self.settings = get_settings()
        self.model = model or self.settings.openai_model
        self.temperature = (
            temperature if temperature is not None else self.settings.openai_temperature
        )
        self._client = None

    @property
    def is_available(self) -> bool:
        return self.settings.has_openai_key

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.settings.has_openai_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Set it in .env or enable offline mode."
                )
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout,
                max_retries=0,  # we handle retries ourselves
            )
        return self._client

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _chat_once(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        used_model = model or self.model
        kwargs: dict[str, Any] = {
            "model": used_model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        start = time.perf_counter()
        completion = client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start
        choice = completion.choices[0].message.content or ""
        usage = completion.usage
        return LLMResponse(
            content=choice,
            model=used_model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
            latency_seconds=latency,
            offline=False,
            raw={"id": getattr(completion, "id", None)},
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        allow_offline: bool | None = None,
    ) -> LLMResponse:
        """
        Send a chat completion request.

        Falls back to offline mode when no API key is configured and allowed.
        """
        offline_ok = (
            self.settings.allow_offline_mode if allow_offline is None else allow_offline
        )
        if not self.is_available:
            if offline_ok:
                logger.warning("OPENAI_API_KEY missing — using offline LLM fallback")
                return self._offline_response(messages, model or self.model)
            raise RuntimeError("OPENAI_API_KEY is required")

        try:
            return self._chat_once(
                messages=messages,
                model=model,
                temperature=temperature,
                response_format=response_format,
            )
        except Exception as exc:
            logger.error("LLM request failed after retries: %s", exc)
            if offline_ok:
                logger.warning("Falling back to offline LLM response")
                return self._offline_response(messages, model or self.model)
            raise

    def chat_json(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Request JSON output and parse it."""
        response = self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        try:
            data = json.loads(response.content)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from LLM; wrapping raw content")
            data = {"raw": response.content, "parse_error": True}
        return data, response

    def _offline_response(self, messages: list[dict[str, str]], model: str) -> LLMResponse:
        """Deterministic template reply for offline / demo mode."""
        user_text = ""
        system_hint = ""
        for msg in messages:
            if msg["role"] == "user":
                user_text = msg["content"]
            if msg["role"] == "system":
                system_hint = msg["content"]

        # Judge-style prompts
        if "STRICT JSON" in system_hint or (
            "intent" in system_hint.lower() and "tone" in system_hint.lower()
        ):
            content = json.dumps(
                {
                    "intent": 8,
                    "tone": 8,
                    "coverage": 8,
                    "grammar": 9,
                    "hallucination": 9,
                    "overall": 8,
                    "reason": (
                        "Offline judge heuristic: generated reply addresses the request with "
                        "professional tone; scores are approximate without live LLM judging."
                    ),
                    "completeness": 8,
                    "professionalism": 8,
                    "helpfulness": 8,
                    "correctness": 8,
                }
            )
        else:
            # Prefer adapting the top retrieved historical reply when present
            import re

            hist = ""
            marker = "Historical Reply:\n"
            if marker in user_text:
                after = user_text.split(marker, 1)[1]
                hist = after.split("\nIntent:", 1)[0].strip()

            incoming = ""
            if "=== INCOMING EMAIL ===" in user_text:
                incoming = user_text.split("=== INCOMING EMAIL ===", 1)[1]
                incoming = incoming.split("=== EVALUATION", 1)[0]

            if hist and len(hist) > 40:
                # Light adaptation: replace historical order IDs with incoming ones when possible
                hist_orders = re.findall(r"#?\d{4,}", hist)
                in_orders = re.findall(r"#?\d{4,}", incoming)
                adapted = hist
                if hist_orders and in_orders:
                    adapted = adapted.replace(hist_orders[0].lstrip("#"), in_orders[0].lstrip("#"))
                content = (
                    f"{adapted}\n\n"
                    "[Adapted from retrieved historical reply — offline mode. "
                    "Set OPENAI_API_KEY for live grounded generation.]"
                )
            else:
                snippet = user_text[-800:] if user_text else "your request"
                content = (
                    "Thank you for your email. I've reviewed your message and the relevant prior cases.\n\n"
                    "Based on similar requests, here is a clear next step: please confirm any account or "
                    "order identifiers mentioned, and I will proceed with the appropriate resolution path. "
                    "If you have additional questions, list them and I will address each one.\n\n"
                    "Best regards\n"
                    "[Offline mode reply — set OPENAI_API_KEY for live generation]\n\n"
                    f"Context excerpt considered:\n{snippet[:400]}"
                )

        return LLMResponse(
            content=content,
            model=f"{model}-offline",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_seconds=0.01,
            offline=True,
        )
