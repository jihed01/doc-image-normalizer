"""Streaming request-size protection before FastAPI parses multipart uploads."""

import json
import os
import threading

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from doc_normalizer.config import (
    DEFAULT_MAX_CONCURRENT_REQUESTS,
    MAX_CONCURRENT_REQUESTS_ENV,
    MAX_NORMALIZE_REQUEST_BODY_BYTES,
)

_NORMALIZE_PATH = "/v1/normalize"


def max_concurrent_requests_from_environment() -> int:
    """Return the positive per-process normalization limit from the environment."""
    raw_value = os.environ.get(
        MAX_CONCURRENT_REQUESTS_ENV,
        str(DEFAULT_MAX_CONCURRENT_REQUESTS),
    )
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(
            f"{MAX_CONCURRENT_REQUESTS_ENV} must be a positive integer."
        ) from error
    if value < 1:
        raise ValueError(f"{MAX_CONCURRENT_REQUESTS_ENV} must be a positive integer.")
    return value


class _RequestBodyTooLargeError(Exception):
    """Internal control-flow exception raised before forwarding an excess chunk."""


class RequestBodyLimitMiddleware:
    """Enforce a streaming request-body cap before multipart parsing.

    The middleware does not buffer the request body. It first rejects an
    oversized Content-Length when present, then independently counts each
    ``http.request`` chunk. The cap applies only to POST /v1/normalize so health
    checks and future routes retain their own request policies.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_body_size: int = MAX_NORMALIZE_REQUEST_BODY_BYTES,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    ) -> None:
        if max_body_size < 1:
            raise ValueError("max_body_size must be a positive integer.")
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be a positive integer.")
        self.app = app
        self.max_body_size = max_body_size
        self._admission = threading.BoundedSemaphore(max_concurrent_requests)

    async def _send_error(
        self,
        send: Send,
        status_code: int,
        code: str,
        message: str,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        body = json.dumps(
            {"detail": {"code": code, "message": message}},
            separators=(",", ":"),
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ]
                + (extra_headers or []),
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != _NORMALIZE_PATH
        ):
            await self.app(scope, receive, send)
            return

        content_lengths = [
            value.strip()
            for name, value in scope.get("headers", [])
            if name.lower() == b"content-length"
        ]
        if content_lengths:
            if len(content_lengths) != 1 or not content_lengths[0].isdigit():
                await self._send_error(
                    send,
                    400,
                    "invalid_content_length",
                    "The request Content-Length header is invalid.",
                )
                return
            if int(content_lengths[0]) > self.max_body_size:
                await self._send_error(
                    send,
                    413,
                    "request_too_large",
                    f"The request body exceeds "
                    f"{self.max_body_size / (1024 * 1024):g} MiB.",
                )
                return

        if not self._admission.acquire(blocking=False):
            await self._send_error(
                send,
                503,
                "normalization_busy",
                "Normalization capacity is full; retry the request shortly.",
                extra_headers=[(b"retry-after", b"1")],
            )
            return

        received_bytes = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_size:
                    raise _RequestBodyTooLargeError
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            try:
                await self.app(scope, limited_receive, tracked_send)
            except _RequestBodyTooLargeError:
                if response_started:
                    raise
                await self._send_error(
                    send,
                    413,
                    "request_too_large",
                    f"The request body exceeds "
                    f"{self.max_body_size / (1024 * 1024):g} MiB.",
                )
        finally:
            self._admission.release()
