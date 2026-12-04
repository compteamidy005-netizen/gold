"""Pluggable structured-JSON LLM provider layer (Gemini / OpenAI-compatible / Ollama)."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any

import requests


class LLMUnavailableError(RuntimeError):
    """Raised when no working live LLM API provider is reachable/authorized."""


class LLMProvider(ABC):
    """Abstract interface returning strict parsed JSON dicts for agent roles."""

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str, schema_hint: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one structured JSON completion."""


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"LLM did not return a valid JSON object: {text[:200]}")


class GeminiLLMClient(LLMProvider):
    """Google Gemini REST API client with native JSON responseMimeType."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash", timeout_sec: int = 30) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        self.timeout_sec = timeout_sec

    def complete_json(self, system_prompt: str, user_prompt: str, schema_hint: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise LLMUnavailableError("GEMINI_API_KEY not set")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        if schema_hint is not None:
            body["generationConfig"]["responseSchema"] = schema_hint
        resp = requests.post(
            url,
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            json=body,
            timeout=self.timeout_sec,
        )
        if resp.status_code in (401, 403, 404):
            raise LLMUnavailableError(f"Gemini API error {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_object(text)


class OpenAICompatibleLLMClient(LLMProvider):
    """Supports OpenAI, OpenRouter, DeepSeek, or local Ollama (/v1/chat/completions)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_sec: int = 30,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
        self.timeout_sec = timeout_sec

    def complete_json(self, system_prompt: str, user_prompt: str, schema_hint: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise LLMUnavailableError("No OpenAI/OpenRouter API key configured")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout_sec)
        if resp.status_code in (401, 403, 404):
            raise LLMUnavailableError(f"LLM endpoint error {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return _extract_json_object(text)


def build_default_llm_client() -> LLMProvider | None:
    """Return configured LLM client if environment variables exist, else None."""
    if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("LLM_BASE_URL"):
        return OpenAICompatibleLLMClient()
    if os.environ.get("GEMINI_API_KEY"):
        return GeminiLLMClient()
    return None
