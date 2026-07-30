"""DeepSeek API client for campaign text generation.

Uses OpenAI-compatible API format to call DeepSeek.
Falls back to local Ollama if no API key configured.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """Lightweight DeepSeek API client using OpenAI-compatible endpoint."""

    BASE_URL = "https://api.deepseek.com/v1"
    DEFAULT_MODEL = "deepseek-chat"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ):
        self._api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self._model = model or os.environ.get("DEEPSEEK_MODEL", self.DEFAULT_MODEL)
        self._base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", self.BASE_URL)

        # Fallback to Ollama
        self._use_fallback = not self._api_key
        self._ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        self._ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")

    @property
    def is_available(self) -> bool:
        """Check if any provider is configured."""
        if self._api_key:
            return True
        return self._check_ollama()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat completion request.

        Args:
            messages: List of {"role": "...", "content": "..."} dicts.
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate.

        Returns:
            Generated text response.
        """
        if self._api_key:
            return self._call_deepseek(messages, temperature, max_tokens)
        else:
            return self._call_ollama(messages, temperature, max_tokens)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        """Generate structured JSON output.

        Uses system prompt to instruct the model to output JSON.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self.chat(messages, temperature=temperature, max_tokens=2048)

        # Try to extract JSON from response
        try:
            # Find JSON block if wrapped in markdown
            if "```json" in response:
                start = response.index("```json") + 7
                end = response.index("```", start)
                json_str = response[start:end].strip()
            elif "```" in response:
                start = response.index("```") + 3
                end = response.index("```", start)
                json_str = response[start:end].strip()
            else:
                json_str = response.strip()

            return json.loads(json_str)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse JSON from response: {e}")
            return {"raw_response": response, "parse_error": str(e)}

    def _call_deepseek(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Call DeepSeek API."""
        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=60) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"DeepSeek API call failed: {e}")
            raise

    def _call_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Call local Ollama API as fallback."""
        import httpx

        # Convert messages to Ollama format
        system_msg = ""
        user_msgs = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                user_msgs.append(msg["content"])

        payload = {
            "model": self._ollama_model,
            "prompt": "\n".join(user_msgs),
            "system": system_msg,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    f"{self._ollama_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
                return response.json()["response"]
        except Exception as e:
            logger.error(f"Ollama call failed: {e}")
            raise

    def _check_ollama(self) -> bool:
        """Check if Ollama is running."""
        try:
            import httpx
            with httpx.Client(timeout=5) as client:
                resp = client.get(f"{self._ollama_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False
