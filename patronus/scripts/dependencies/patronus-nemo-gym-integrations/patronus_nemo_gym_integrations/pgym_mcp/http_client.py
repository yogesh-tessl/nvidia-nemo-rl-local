"""HTTP client helpers for OpenAI Responses agent."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from httpx_aiohttp import HttpxAiohttpClient
from openai import AsyncOpenAI

_REDACT_HEADERS = frozenset({"authorization", "api-key", "x-api-key", "cookie"})


class AsyncRecordingClient(HttpxAiohttpClient):
    def __init__(
        self,
        *,
        output_dir: Path,
        record_patterns: tuple[str, ...] = ("/v1/responses",),
        persist: Literal["none", "latest", "all"] = "latest",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._output_dir = output_dir
        self._record_patterns = record_patterns
        self._persist = persist
        self._counter = 0
        self._counter_lock = asyncio.Lock()

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        await request.aread()
        start = time.perf_counter()
        response = await super().send(request, **kwargs)
        duration_ms = (time.perf_counter() - start) * 1000

        if not kwargs.get("stream", False):
            await response.aread()

        if self._should_record(request.url):
            await self._write_dump(request=request, response=response, duration_ms=duration_ms)
        return response

    def _should_record(self, url: httpx.URL) -> bool:
        return any(pattern in url.path for pattern in self._record_patterns)

    async def _write_dump(
        self,
        *,
        request: httpx.Request,
        response: httpx.Response,
        duration_ms: float,
    ) -> None:
        if self._persist == "none":
            return

        self._output_dir.mkdir(parents=True, exist_ok=True)
        async with self._counter_lock:
            self._counter += 1
            counter = self._counter

        filename = f"{counter:04d}.json" if self._persist == "all" else "dump.json"
        payload = {
            "sequence": counter,
            "timestamp": datetime.now(UTC).isoformat(),
            "duration_ms": round(duration_ms, 2),
            "request": {
                "method": request.method,
                "url": str(request.url),
                "headers": self._redact_headers(dict(request.headers)),
                "body": self._decode_bytes(request.content),
            },
            "response": {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "body": self._decode_bytes(response.content),
            },
        }

        try:
            await asyncio.to_thread(
                (self._output_dir / filename).write_text,
                json.dumps(payload, indent=2, default=str),
                "utf-8",
            )
        except OSError:
            pass

    def _decode_bytes(self, payload: bytes) -> Any:
        if not payload:
            return None
        try:
            return json.loads(payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return payload.decode("utf-8", errors="replace")

    def _redact_headers(self, headers: dict[str, str]) -> dict[str, str]:
        return {k: "[REDACTED]" if k.lower() in _REDACT_HEADERS else v for k, v in headers.items()}


def create_oai_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    max_retries: int = 10,
    debug_dir: Path | None = None,
    prefix: str = "default",
    persist: Literal["none", "latest", "all"] = "latest",
    http_client: httpx.AsyncClient | None = None,
    **kwargs: Any,
) -> AsyncOpenAI:
    if http_client is not None and debug_dir is not None:
        raise ValueError("Pass either http_client or debug_dir, not both.")

    resolved_http_client = http_client
    if resolved_http_client is None:
        if debug_dir is None:
            resolved_http_client = HttpxAiohttpClient()
        else:
            resolved_http_client = AsyncRecordingClient(
                output_dir=debug_dir / "oai" / prefix,
                persist=persist,
            )

    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=max_retries,
        http_client=resolved_http_client,
        **kwargs,
    )
