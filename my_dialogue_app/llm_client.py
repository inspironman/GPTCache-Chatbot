import json
from typing import Dict, Iterator, List
import httpx


class GroqClientError(RuntimeError):
    """Raised when the Groq API key is missing or the request fails."""


class GroqClient:
    """Lightweight client for Groq's OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-20b",
        base_url: str = "https://api.groq.com/openai/v1/chat/completions",
        timeout: float = 30.0,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise GroqClientError(
                "GROQ_API_KEY is not set. Add it to my_dialogue_app/.env or your environment."
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """Send chat messages to Groq and return the assistant's reply."""
        headers = self._headers()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.base_url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:200] if exc.response is not None else str(exc)
            raise GroqClientError(
                f"Groq API error ({exc.response.status_code}): {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise GroqClientError(f"Network error contacting Groq: {exc}") from exc

        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise GroqClientError(f"Unexpected Groq response format: {data}") from exc

    def chat_stream(
        self, messages: List[Dict[str, str]], temperature: float = 0.7
    ) -> Iterator[str]:
        """Stream assistant reply chunks from Groq via Server-Sent Events."""
        headers = self._headers()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST", self.base_url, headers=headers, json=payload
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                            delta = chunk["choices"][0]["delta"].get("content")
                            if delta:
                                yield delta
                        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                            continue
        except httpx.HTTPStatusError as exc:
            detail = ""
            if exc.response is not None:
                try:
                    detail = exc.response.read().decode("utf-8", errors="ignore")[:200]
                except Exception:
                    detail = str(exc)
            raise GroqClientError(
                f"Groq API error ({exc.response.status_code}): {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise GroqClientError(f"Network error contacting Groq: {exc}") from exc
