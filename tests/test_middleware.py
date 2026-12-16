import asyncio
import json
from collections.abc import Iterable
from typing import Any

import pytest

from doc_normalizer.api.middleware import (
    RequestBodyLimitMiddleware,
    max_concurrent_requests_from_environment,
)


def run_request(
    chunks: Iterable[bytes],
    *,
    limit: int,
    headers: list[tuple[bytes, bytes]] | None = None,
    path: str = "/v1/normalize",
    method: str = "POST",
) -> tuple[int, bytes, bytes, int]:
    request_messages = list(chunks)
    received_count = 0
    forwarded = bytearray()
    events: list[dict[str, Any]] = []
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": method,
        "path": path,
        "headers": headers or [],
    }

    async def receive() -> dict[str, Any]:
        nonlocal received_count
        if received_count >= len(request_messages):
            return {"type": "http.disconnect"}
        index = received_count
        received_count += 1
        return {
            "type": "http.request",
            "body": request_messages[index],
            "more_body": index < len(request_messages) - 1,
        }

    async def send(message: dict[str, Any]) -> None:
        events.append(message)

    async def downstream(
        _scope: dict[str, Any],
        inner_receive: Any,
        inner_send: Any,
    ) -> None:
        while True:
            message = await inner_receive()
            if message["type"] == "http.disconnect":
                break
            forwarded.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await inner_send({"type": "http.response.start", "status": 200, "headers": []})
        await inner_send(
            {"type": "http.response.body", "body": bytes(forwarded), "more_body": False}
        )

    asyncio.run(
        RequestBodyLimitMiddleware(downstream, max_body_size=limit)(
            scope,
            receive,
            send,
        )
    )
    response_start = next(
        event for event in events if event["type"] == "http.response.start"
    )
    response_body = next(
        event for event in events if event["type"] == "http.response.body"
    )
    return (
        response_start["status"],
        response_body["body"],
        bytes(forwarded),
        received_count,
    )


def test_body_at_limit_is_forwarded_unchanged() -> None:
    status, response, forwarded, _ = run_request([b"1234", b"567890"], limit=10)

    assert status == 200
    assert response == b"1234567890"
    assert forwarded == b"1234567890"


def test_declared_content_length_over_limit_is_rejected_without_reading() -> None:
    status, body, forwarded, received = run_request(
        [b"oversized"],
        limit=8,
        headers=[(b"content-length", b"9")],
    )

    assert status == 413
    assert json.loads(body)["detail"]["code"] == "request_too_large"
    assert forwarded == b""
    assert received == 0


@pytest.mark.parametrize(
    "content_lengths",
    [
        [b"abc"],
        [b"-1"],
        [b""],
        [b"1", b"2"],
        [b"10", b"100"],
    ],
    ids=[
        "non-numeric",
        "negative",
        "empty",
        "duplicate-identical",
        "duplicate-contradictory",
    ],
)
def test_invalid_content_length_is_rejected_without_reading(
    content_lengths: list[bytes],
) -> None:
    status, body, forwarded, received = run_request(
        [b"123456"],
        limit=10,
        headers=[(b"content-length", value) for value in content_lengths],
    )

    assert status == 400
    assert json.loads(body)["detail"]["code"] == "invalid_content_length"
    assert forwarded == b""
    assert received == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_body_size": 0},
        {"max_body_size": -1},
        {"max_concurrent_requests": 0},
        {"max_concurrent_requests": -1},
    ],
    ids=[
        "zero-body-size",
        "negative-body-size",
        "zero-concurrency",
        "negative-concurrency",
    ],
)
def test_middleware_rejects_non_positive_limits(
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        RequestBodyLimitMiddleware(lambda *_: None, **kwargs)


@pytest.mark.parametrize(
    "headers",
    [[], [(b"content-length", b"1")]],
    ids=("missing-content-length", "false-small-content-length"),
)
def test_actual_stream_over_limit_is_rejected_before_excess_chunk_is_forwarded(
    headers: list[tuple[bytes, bytes]],
) -> None:
    status, body, forwarded, received = run_request(
        [b"123456", b"78901"],
        limit=10,
        headers=headers,
    )

    assert status == 413
    assert json.loads(body)["detail"]["code"] == "request_too_large"
    assert forwarded == b"123456"
    assert received == 2


def test_limit_does_not_apply_to_other_paths_or_methods() -> None:
    status, response, forwarded, _ = run_request(
        [b"oversized"],
        limit=8,
        headers=[(b"content-length", b"9")],
        path="/health",
        method="GET",
    )

    assert status == 200
    assert response == b"oversized"
    assert forwarded == b"oversized"


def test_admission_limit_rejects_before_read_and_preserves_413_priority() -> None:
    async def scenario() -> tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, int],
    ]:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        read_counts = {"first": 0, "busy": 0, "oversized": 0, "after": 0}

        async def downstream(
            scope: dict[str, Any],
            receive: Any,
            send: Any,
        ) -> None:
            request_id = dict(scope["headers"])[b"x-request-id"].decode()
            await receive()
            if request_id == "first":
                first_started.set()
                await release_first.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {
                    "type": "http.response.body",
                    "body": b"ok",
                    "more_body": False,
                }
            )

        middleware = RequestBodyLimitMiddleware(
            downstream,
            max_body_size=10,
            max_concurrent_requests=1,
        )

        def make_scope(request_id: str, content_length: bytes) -> dict[str, Any]:
            return {
                "type": "http",
                "asgi": {"version": "3.0"},
                "method": "POST",
                "path": "/v1/normalize",
                "headers": [
                    (b"x-request-id", request_id.encode()),
                    (b"content-length", content_length),
                ],
            }

        def make_io(request_id: str) -> tuple[Any, list[dict[str, Any]]]:
            events: list[dict[str, Any]] = []

            async def receive() -> dict[str, Any]:
                read_counts[request_id] += 1
                return {
                    "type": "http.request",
                    "body": b"x",
                    "more_body": False,
                }

            async def send(message: dict[str, Any]) -> None:
                events.append(message)

            return receive, events

        async def invoke(request_id: str, length: bytes) -> dict[str, Any]:
            receive, events = make_io(request_id)
            await middleware(
                make_scope(request_id, length),
                receive,
                lambda message: send_event(events, message),
            )
            return {
                "status": next(
                    event["status"]
                    for event in events
                    if event["type"] == "http.response.start"
                ),
                "headers": next(
                    event["headers"]
                    for event in events
                    if event["type"] == "http.response.start"
                ),
                "body": next(
                    event["body"]
                    for event in events
                    if event["type"] == "http.response.body"
                ),
            }

        async def send_event(
            events: list[dict[str, Any]],
            message: dict[str, Any],
        ) -> None:
            events.append(message)

        first_receive, first_events = make_io("first")
        first_task = asyncio.create_task(
            middleware(
                make_scope("first", b"1"),
                first_receive,
                lambda message: send_event(first_events, message),
            )
        )
        await first_started.wait()
        busy = await invoke("busy", b"1")
        oversized = await invoke("oversized", b"11")
        release_first.set()
        await first_task
        after = await invoke("after", b"1")
        return busy, oversized, after, read_counts

    busy, oversized, after, read_counts = asyncio.run(scenario())

    assert busy["status"] == 503
    assert json.loads(busy["body"])["detail"]["code"] == "normalization_busy"
    assert (b"retry-after", b"1") in busy["headers"]
    assert oversized["status"] == 413
    assert json.loads(oversized["body"])["detail"]["code"] == "request_too_large"
    assert after["status"] == 200
    assert read_counts == {"first": 1, "busy": 0, "oversized": 0, "after": 1}


def test_max_concurrent_requests_environment_defaults_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", raising=False)
    assert max_concurrent_requests_from_environment() == 1

    monkeypatch.setenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", "3")
    assert max_concurrent_requests_from_environment() == 3

    monkeypatch.setenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        max_concurrent_requests_from_environment()
        monkeypatch.setenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", "-2")
    with pytest.raises(ValueError, match="positive integer"):
        max_concurrent_requests_from_environment()

    monkeypatch.setenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", "abc")
    with pytest.raises(ValueError, match="positive integer"):
        max_concurrent_requests_from_environment()

    monkeypatch.setenv("DOC_NORMALIZER_MAX_CONCURRENT_REQUESTS", "")
    with pytest.raises(ValueError, match="positive integer"):
        max_concurrent_requests_from_environment()


def test_streamed_413_releases_the_admission_slot() -> None:
    async def scenario() -> tuple[int, int]:
        def scope() -> dict[str, Any]:
            return {
                "type": "http",
                "asgi": {"version": "3.0"},
                "method": "POST",
                "path": "/v1/normalize",
                "headers": [],
            }

        async def invoke(chunks: list[bytes]) -> int:
            events: list[dict[str, Any]] = []
            index = 0

            async def receive() -> dict[str, Any]:
                nonlocal index
                chunk = chunks[index]
                index += 1
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": index < len(chunks),
                }

            async def send(message: dict[str, Any]) -> None:
                events.append(message)

            await middleware(scope(), receive, send)
            return next(
                event["status"]
                for event in events
                if event["type"] == "http.response.start"
            )

        async def downstream(
            _scope: dict[str, Any],
            receive: Any,
            send: Any,
        ) -> None:
            while True:
                message = await receive()
                if not message.get("more_body", False):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {"type": "http.response.body", "body": b"ok", "more_body": False}
            )

        middleware = RequestBodyLimitMiddleware(
            downstream,
            max_body_size=5,
            max_concurrent_requests=1,
        )
        oversized_status = await invoke([b"12345", b"x"])
        accepted_status = await invoke([b"x"])
        return oversized_status, accepted_status

    assert asyncio.run(scenario()) == (413, 200)


def test_downstream_exception_releases_admission_slot() -> None:
    async def scenario() -> tuple[bool, int]:
        async def failing_downstream(
            _scope: dict[str, Any],
            _receive: Any,
            _send: Any,
        ) -> None:
            raise RuntimeError("Simulated downstream failure")

        async def successful_downstream(
            _scope: dict[str, Any],
            _receive: Any,
            send: Any,
        ) -> None:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {"type": "http.response.body", "body": b"ok", "more_body": False}
            )

        middleware = RequestBodyLimitMiddleware(
            failing_downstream,
            max_body_size=10,
            max_concurrent_requests=1,
        )

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "method": "POST",
            "path": "/v1/normalize",
            "headers": [],
        }

        async def receive() -> dict[str, Any]:
            return {
                "type": "http.request",
                "body": b"x",
                "more_body": False,
            }

        async def send(_message: dict[str, Any]) -> None:
            pass

        with pytest.raises(RuntimeError, match="Simulated downstream failure"):
            await middleware(scope, receive, send)

        middleware.app = successful_downstream
        events: list[dict[str, Any]] = []

        async def collect_send(message: dict[str, Any]) -> None:
            events.append(message)

        await middleware(scope, receive, collect_send)

        status = next(
            event["status"]
            for event in events
            if event["type"] == "http.response.start"
        )
        return True, status

    exception_propagated, status = asyncio.run(scenario())

    assert exception_propagated is True
    assert status == 200


def test_client_disconnect_releases_admission_slot() -> None:
    async def scenario() -> int:
        middleware: RequestBodyLimitMiddleware

        messages = [
            {
                "type": "http.request",
                "body": b"x",
                "more_body": True,
            },
            {"type": "http.disconnect"},
        ]
        index = 0

        async def receive() -> dict[str, Any]:
            nonlocal index
            message = messages[index]
            index += 1
            return message

        async def send(_message: dict[str, Any]) -> None:
            pass

        async def downstream(
            _scope: dict[str, Any],
            inner_receive: Any,
            _send: Any,
        ) -> None:
            while True:
                message = await inner_receive()
                if message["type"] == "http.disconnect":
                    break

        middleware = RequestBodyLimitMiddleware(
            downstream,
            max_body_size=10,
            max_concurrent_requests=1,
        )

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "method": "POST",
            "path": "/v1/normalize",
            "headers": [],
        }

        await middleware(scope, receive, send)

        async def successful_downstream(
            _scope: dict[str, Any],
            _receive: Any,
            inner_send: Any,
        ) -> None:
            await inner_send(
                {"type": "http.response.start", "status": 200, "headers": []}
            )
            await inner_send(
                {
                    "type": "http.response.body",
                    "body": b"ok",
                    "more_body": False,
                }
            )

        middleware.app = successful_downstream

        events: list[dict[str, Any]] = []

        async def collect_send(message: dict[str, Any]) -> None:
            events.append(message)

        await middleware(scope, receive, collect_send)

        return next(
            event["status"]
            for event in events
            if event["type"] == "http.response.start"
        )

    assert asyncio.run(scenario()) == 200
