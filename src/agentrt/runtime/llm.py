# Copyright 2025 TraderX. All rights reserved.
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Request JSON from Chat Completions and leave schema validation to the caller."""

from __future__ import annotations

import json
import os

import httpx
from typing import Any, Dict, Optional, Protocol, Tuple

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "deepseek": {"hosts": ("api.deepseek.com",), "base_url": DEFAULT_BASE_URL,
                 "model": DEFAULT_MODEL, "family": "deepseek", "max_tokens": 8000},
}


class LLMError(Exception):
    """The model could not produce a structured answer."""


class LLMOutputError(LLMError):
    """The model answered, but not with a usable JSON object (truncated, no JSON,
    invalid JSON, not an object) - an invalid answer rather than an unavailable model."""


class StructuredLLM(Protocol):
    model: str

    def available(self) -> Tuple[bool, Optional[str]]: ...

    async def generate(self, system: str, prompt: str, schema_name: str,
                       schema: Dict[str, Any]) -> Dict[str, Any]: ...


class ChatCompletionsLLM:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 http_client: Any = None, timeout: float = 90.0, max_retries: int = 2,
                 provider: Optional[str] = None):
        declared = (provider or os.getenv("AGENT_LLM_PROVIDER") or "").strip().lower()
        self.declared_provider = declared or None
        spec = PROVIDERS.get(declared or "deepseek", {})
        self.model = model or os.getenv("AGENT_LLM_MODEL") or spec.get("model") or DEFAULT_MODEL
        self.base_url = (base_url or os.getenv("AGENT_LLM_BASE_URL") or spec.get("base_url")
                         or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = os.getenv("AGENT_LLM_API_KEY") if api_key is None else api_key
        self._http_client = http_client
        self._timeout = timeout
        self._max_retries = max(0, max_retries)
        self.last_call: Dict[str, Any] = {}

    @property
    def endpoint(self) -> str:
        return self.base_url

    @property
    def provider(self) -> str:
        """Who answers, from the endpoint's host: a known provider only on its
        official host and only if it is the provider that was declared."""
        at_endpoint = provider_of(self.base_url)
        declared = self.declared_provider
        if declared and declared not in PROVIDERS:
            return f"unknown:{declared}"
        if declared and at_endpoint in PROVIDERS and at_endpoint != declared:
            return f"mismatch:{declared}@{_host(self.base_url)}"
        return at_endpoint

    def provider_problem(self) -> Optional[str]:
        provider = self.provider
        if provider.startswith("unknown:"):
            return f"unknown provider {provider.split(':', 1)[1]!r}"
        if provider.startswith("mismatch:"):
            return (f"provider {self.declared_provider!r} does not match the endpoint "
                    f"{_host(self.base_url)!r}")
        return None

    def available(self) -> Tuple[bool, Optional[str]]:
        problem = self.provider_problem()
        if problem:
            return False, f"model unavailable: {problem}"
        if not self.api_key:
            return False, "model unavailable: AGENT_LLM_API_KEY is not configured"
        return True, None

    async def generate(self, system: str, prompt: str, schema_name: str,
                       schema: Dict[str, Any]) -> Dict[str, Any]:
        ok, reason = self.available()
        if not ok:
            raise LLMError(reason)

        spec = PROVIDERS[self.provider]
        self.last_call = {"model": self.model, "provider": self.provider, "endpoint": self.base_url,
                          "request_id": None, "stop_reason": None, "usage": None}
        instructions = (system + "\n\nRespond with one JSON object matching this JSON Schema:\n"
                        + json.dumps(schema))
        payload = {"model": self.model, "max_tokens": spec["max_tokens"],
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": instructions},
                                {"role": "user", "content": prompt}]}
        if self.provider == "deepseek":
            payload["thinking"] = {"type": "disabled"}
        try:
            if self._http_client is not None:
                response = await self._complete(self._http_client, payload)
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await self._complete(client, payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"model call timed out ({schema_name})") from exc
        except httpx.RequestError as exc:
            raise LLMError("model endpoint unreachable") from exc

        self.last_call["request_id"] = response.headers.get("x-request-id") or response.headers.get("request-id")
        if response.status_code == 429:
            raise LLMError("model rate limited (429)")
        if not response.is_success:
            raise LLMError(f"model call failed: HTTP {response.status_code}")
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice["message"]
            text = message.get("content")
            stop_reason = choice.get("finish_reason")
            usage = body.get("usage") or {}
            self.last_call.update(model=body.get("model") or self.model,
                                  stop_reason=stop_reason,
                                  usage={"input_tokens": usage.get("prompt_tokens"),
                                         "output_tokens": usage.get("completion_tokens")} if usage else None)
            refusal = message.get("refusal")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMOutputError(f"model returned an invalid {schema_name} response") from exc
        if refusal or stop_reason == "content_filter":
            raise LLMError(f"model declined the {schema_name} request")
        if stop_reason == "length":
            raise LLMOutputError(f"model output truncated ({schema_name})")
        if not isinstance(text, str) or not text.strip():
            raise LLMOutputError(f"model returned no {schema_name} JSON")
        text = text.strip()
        if text.startswith("```"):  # tolerate a fenced answer; the content is still validated
            text = text.strip("`").removeprefix("json").strip()
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise LLMOutputError(f"model returned invalid JSON for {schema_name}") from exc
        if not isinstance(data, dict):
            raise LLMOutputError(f"model returned a non-object {schema_name}")
        return data


    async def _complete(self, client: httpx.AsyncClient, payload: Dict[str, Any]) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self._max_retries + 1):
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers,
                    follow_redirects=False,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == self._max_retries:
                    raise
                continue
            if response.status_code < 500 or attempt == self._max_retries:
                return response
        raise AssertionError("retry loop exhausted")


def _host(base_url: str) -> str:
    from urllib.parse import urlparse

    return (urlparse(base_url).hostname or "").lower() or "<invalid>"


def provider_of(base_url: str) -> str:
    """The known provider whose official host this is, else ``unknown:<host>``."""
    from urllib.parse import urlparse

    endpoint = urlparse(base_url)
    host = _host(base_url)
    if (endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
            or (endpoint.scheme != "https" and host not in {"localhost", "127.0.0.1"})):
        return f"unknown:{host}"
    for name, spec in PROVIDERS.items():
        if host in spec["hosts"]:
            return name
    return f"unknown:{host}"


def default_llm() -> Optional[ChatCompletionsLLM]:
    """The configured model client, or None when no model is configured at all.

    A client that is configured but unusable (unknown provider, missing key)
    is returned too, so the status endpoint and every fallback carry its reason.
    """
    client = ChatCompletionsLLM()
    configured = client.api_key or os.getenv("AGENT_LLM_PROVIDER") or os.getenv("AGENT_LLM_BASE_URL")
    return client if client.available()[0] or configured else None


def llm_status(llm: Optional[StructuredLLM]) -> Tuple[bool, Optional[str]]:
    """Availability of an optional model, with the reason the rule path is used."""
    if llm is None:
        return False, "model unavailable: AGENT_LLM_API_KEY is not configured"
    return llm.available()
