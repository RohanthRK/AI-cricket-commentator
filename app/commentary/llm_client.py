from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import AsyncIterator, Literal, Optional

import httpx

from app.utils.config import LLMConfig
from app.utils.cost import SessionCostTracker

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class LLMClient:
    """
    Persistent async HTTP client for Gemini and OpenAI-compatible APIs.

    Reuses TCP/TLS connections across balls to minimize latency, retries transient
    429/503 errors with short backoff, and tracks token usage + cost.
    """

    def __init__(
        self,
        config: LLMConfig,
        cost_tracker: Optional[SessionCostTracker] = None,
        max_retries: int = 2,
    ) -> None:
        self.config = config
        self.cost = cost_tracker or SessionCostTracker()
        self.max_retries = max_retries
        self._cooldowns: dict[str, float] = {}
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(config.request_timeout_sec),
            http2=False,
        )

    def mark_cooldown(self, model: str, seconds: float = 60.0) -> None:
        self._cooldowns[model] = time.monotonic() + seconds

    def candidate_models(self, primary: str, extras: Optional[list[str]] = None) -> list[str]:
        """Return ordered unique models skipping ones currently in rate-limit cooldown."""
        now = time.monotonic()
        ordered: list[str] = []
        for m in [primary, *(extras or []), *self.config.fallback_models]:
            if m and m not in ordered:
                ordered.append(m)
        active = [m for m in ordered if self._cooldowns.get(m, 0.0) <= now]
        return active if active else ordered

    async def close(self) -> None:
        await self._http.aclose()

    async def warm_connection(self) -> None:
        """Pre-establish TLS/HTTP keep-alive socket at startup to shave ~3-4s off ball #1."""
        if self.config.provider != "gemini":
            return
        try:
            await self._http.get("https://generativelanguage.googleapis.com/", timeout=6.0)
        except Exception:
            pass

    def validate_credentials(self) -> None:
        if self.config.provider == "gemini" and not self.config.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in .env or environment variables.")
        if self.config.provider == "openai" and not self.config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is missing. Set it in .env or environment variables.")

    async def _post_with_retry(
        self,
        url: str,
        payload: dict,
        headers: Optional[dict[str, str]] = None,
        retry_on_status: bool = True,
    ) -> httpx.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._http.post(url, headers=headers, json=payload)
                if (
                    retry_on_status
                    and resp.status_code in _RETRYABLE_STATUS_CODES
                    and attempt < self.max_retries
                ):
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.6 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    async def generate_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: Optional[list[bytes]] = None,
        purpose: Literal["vision", "commentary"] = "vision",
        max_output_tokens: int = 300,
        retry_on_status: bool = True,
    ) -> str:
        t0 = time.perf_counter()
        if self.config.provider == "gemini":
            text, in_tok, out_tok, cached_tok = await self._gemini_generate(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images_jpeg=images_jpeg or [],
                max_output_tokens=max_output_tokens,
                json_mode=True,
                retry_on_status=retry_on_status,
            )
        else:
            text, in_tok, out_tok, cached_tok = await self._openai_generate(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images_jpeg=images_jpeg or [],
                max_output_tokens=max_output_tokens,
                json_mode=True,
                retry_on_status=retry_on_status,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        bucket = self.cost.vision if purpose == "vision" else self.cost.commentary
        bucket.record(model, in_tok, out_tok, latency_ms, cached_tok)
        return text

    async def stream_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: Optional[list[bytes]] = None,
        purpose: Literal["vision", "commentary"] = "commentary",
        max_output_tokens: int = 160,
        temperature: float = 0.75,
        retry_on_status: bool = True,
    ) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        in_tok = 0
        out_tok = 0
        cached_tok = 0

        if self.config.provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:streamGenerateContent?alt=sse&key={self.config.gemini_api_key}"
            )
            headers = None
            payload = self._build_gemini_payload(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images_jpeg=images_jpeg or [],
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                json_mode=False,
            )
        else:
            url = f"{self.config.openai_base_url.rstrip('/')}/chat/completions"
            headers = {"Authorization": f"Bearer {self.config.openai_api_key}"}
            payload = self._build_openai_payload(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                images_jpeg=images_jpeg or [],
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                json_mode=False,
                stream=True,
            )

        for attempt in range(self.max_retries + 1):
            try:
                async with self._http.stream("POST", url, headers=headers, json=payload) as resp:
                    if (
                        retry_on_status
                        and resp.status_code in _RETRYABLE_STATUS_CODES
                        and attempt < self.max_retries
                    ):
                        await resp.aread()
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        chunk = json.loads(data_str)

                        if self.config.provider == "gemini":
                            usage = chunk.get("usageMetadata") or {}
                            if usage:
                                in_tok = usage.get("promptTokenCount", in_tok)
                                out_tok = usage.get("candidatesTokenCount", out_tok)
                                cached_tok = usage.get("cachedContentTokenCount", cached_tok)
                            for cand in chunk.get("candidates", []):
                                parts = cand.get("content", {}).get("parts", [])
                                for part in parts:
                                    delta = part.get("text")
                                    if delta:
                                        yield delta
                        else:
                            usage = chunk.get("usage") or {}
                            if usage:
                                in_tok = usage.get("prompt_tokens", in_tok)
                                out_tok = usage.get("completion_tokens", out_tok)
                                details = usage.get("prompt_tokens_details") or {}
                                cached_tok = details.get("cached_tokens", cached_tok)
                            for choice in chunk.get("choices", []):
                                delta = choice.get("delta", {}).get("content")
                                if delta:
                                    yield delta
                    break
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < self.max_retries:
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                raise

        latency_ms = (time.perf_counter() - t0) * 1000.0
        bucket = self.cost.vision if purpose == "vision" else self.cost.commentary
        bucket.record(model, in_tok, out_tok, latency_ms, cached_tok)

    async def _gemini_generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: list[bytes],
        max_output_tokens: int,
        json_mode: bool,
        retry_on_status: bool = True,
    ) -> tuple[str, int, int, int]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.config.gemini_api_key}"
        )
        payload = self._build_gemini_payload(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_jpeg=images_jpeg,
            max_output_tokens=max_output_tokens,
            temperature=0.1 if json_mode else 0.7,
            json_mode=json_mode,
        )
        resp = await self._post_with_retry(url, payload, retry_on_status=retry_on_status)
        data = resp.json()

        usage = data.get("usageMetadata") or {}
        in_tok = usage.get("promptTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        cached_tok = usage.get("cachedContentTokenCount", 0)

        parts = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [])
        )
        text = "".join(p.get("text", "") for p in parts)
        return text, in_tok, out_tok, cached_tok

    async def _openai_generate(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: list[bytes],
        max_output_tokens: int,
        json_mode: bool,
        retry_on_status: bool = True,
    ) -> tuple[str, int, int, int]:
        url = f"{self.config.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.config.openai_api_key}"}
        payload = self._build_openai_payload(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images_jpeg=images_jpeg,
            max_output_tokens=max_output_tokens,
            temperature=0.1 if json_mode else 0.7,
            json_mode=json_mode,
            stream=False,
        )
        resp = await self._post_with_retry(
            url, payload, headers=headers, retry_on_status=retry_on_status
        )
        data = resp.json()

        usage = data.get("usage") or {}
        in_tok = usage.get("prompt_tokens", 0)
        out_tok = usage.get("completion_tokens", 0)
        cached_tok = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

        text = data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
        return text, in_tok, out_tok, cached_tok

    @staticmethod
    def _build_gemini_payload(
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: list[bytes],
        max_output_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> dict:
        parts: list[dict] = []
        for img in images_jpeg:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img).decode("ascii"),
                    }
                }
            )
        parts.append({"text": user_prompt})

        gen_cfg: dict = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if model.startswith("gemini-2.5"):
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        elif model.startswith("gemini-3"):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }

    @staticmethod
    def _build_openai_payload(
        model: str,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: list[bytes],
        max_output_tokens: int,
        temperature: float,
        json_mode: bool,
        stream: bool,
    ) -> dict:
        user_content: list[dict] = [{"type": "text", "text": user_prompt}]
        for img in images_jpeg:
            b64 = base64.b64encode(img).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                }
            )

        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload
