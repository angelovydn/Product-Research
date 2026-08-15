from datetime import UTC, datetime

import httpx
import pytest

from product_research.fetcher import (
    USER_AGENT,
    FetchFailed,
    FetchFailureCode,
    FetchLimits,
    SafeFetcher,
)
from product_research.url_policy import (
    HostRule,
    NavigationFailureCode,
    NavigationRejected,
    URLPolicy,
)

PUBLIC_V4 = "93.184.216.34"
FETCHED_AT = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)


class FakeResolver:
    def __init__(self, answers: dict[str, tuple[str, ...]]) -> None:
        self.answers = answers

    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        del port
        return self.answers[hostname]


class ChunkStream(httpx.SyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


def policy() -> URLPolicy:
    return URLPolicy(
        (
            HostRule("allowed.example"),
            HostRule("redirect.example"),
            HostRule("127.0.0.1"),
        ),
        resolver=FakeResolver(
            {
                "allowed.example": (PUBLIC_V4,),
                "redirect.example": ("93.184.216.35",),
            }
        ),
    )


def fetch_with_handler(
    handler,
    *,
    limits: FetchLimits | None = None,
    target: str = "https://allowed.example/start",
):
    with SafeFetcher(
        policy(),
        limits=limits,
        transport=httpx.MockTransport(handler),
        clock=lambda: FETCHED_AT,
    ) as fetcher:
        return fetcher.fetch(target)


@pytest.mark.parametrize(
    "content_type", ["text/html", "text/html; charset=utf-8", "application/xhtml+xml"]
)
def test_html_responses_under_the_limit_are_accepted(content_type: str) -> None:
    requested_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_headers.append(request.headers)
        return httpx.Response(
            200,
            headers={"Content-Type": content_type},
            content=b"<html><body>safe fixture</body></html>",
        )

    page = fetch_with_handler(handler)

    assert page.final_url == "https://allowed.example/start"
    assert page.status_code == 200
    assert page.content_type == content_type.partition(";")[0]
    assert page.body == b"<html><body>safe fixture</body></html>"
    assert page.response_size == len(page.body)
    assert page.fetched_at == FETCHED_AT
    assert page.fetched_at.tzinfo is not None
    assert page.redirect_history == ()
    assert page.resolved_addresses == (PUBLIC_V4,)
    assert requested_headers[0]["user-agent"] == USER_AGENT


def test_same_policy_relative_redirect_is_revalidated_and_followed() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/final#ignored"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=UTF-8"},
            content=b"<html>final</html>",
        )

    page = fetch_with_handler(handler)

    assert requested_urls == [
        "https://allowed.example/start",
        "https://allowed.example/final",
    ]
    assert page.final_url == "https://allowed.example/final"
    assert len(page.redirect_history) == 1
    assert page.redirect_history[0].target_url == "https://allowed.example/final"


def test_redirect_to_unauthorized_host_is_never_fetched() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://attacker.test/internal"})

    with pytest.raises(NavigationRejected) as caught:
        fetch_with_handler(handler)

    assert caught.value.code is NavigationFailureCode.HOST_NOT_ALLOWED
    assert requested_urls == ["https://allowed.example/start"]


def test_allowed_initial_url_redirecting_to_loopback_never_fetches_loopback() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://127.0.0.1/admin"})

    with pytest.raises(NavigationRejected) as caught:
        fetch_with_handler(handler)

    assert caught.value.code is NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS
    assert requested_urls == ["https://allowed.example/start"]


def test_redirect_loop_stops_at_the_configured_limit() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        location = "/second" if request.url.path == "/start" else "/start"
        return httpx.Response(302, headers={"Location": location})

    with pytest.raises(FetchFailed) as caught:
        fetch_with_handler(
            handler,
            limits=FetchLimits(max_redirects=2, max_requests=6),
        )

    assert caught.value.code is FetchFailureCode.REDIRECT_LIMIT_EXCEEDED
    assert requested_urls == [
        "https://allowed.example/start",
        "https://allowed.example/second",
        "https://allowed.example/start",
    ]


def test_request_limit_is_independent_from_redirect_limit() -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": f"/hop-{len(requested_urls)}"})

    with pytest.raises(FetchFailed) as caught:
        fetch_with_handler(
            handler,
            limits=FetchLimits(max_redirects=5, max_requests=2),
        )

    assert caught.value.code is FetchFailureCode.REQUEST_LIMIT_EXCEEDED
    assert len(requested_urls) == 2


@pytest.mark.parametrize(
    "content_type", ["application/zip", "application/octet-stream", "image/png", None]
)
def test_non_html_content_types_are_rejected(content_type: str | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        headers = {"Content-Type": content_type} if content_type is not None else {}
        return httpx.Response(200, headers=headers, content=b"not html")

    with pytest.raises(FetchFailed) as caught:
        fetch_with_handler(handler)

    assert caught.value.code is FetchFailureCode.UNSUPPORTED_CONTENT_TYPE


def test_declared_oversized_response_is_rejected_before_body_read() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html", "Content-Length": "11"},
            stream=ChunkStream((b"small",)),
        )

    with pytest.raises(FetchFailed) as caught:
        fetch_with_handler(handler, limits=FetchLimits(max_response_bytes=10))

    assert caught.value.code is FetchFailureCode.RESPONSE_TOO_LARGE


def test_streamed_body_is_stopped_when_it_crosses_the_size_limit() -> None:
    yielded_chunks: list[bytes] = []

    class ObservedStream(httpx.SyncByteStream):
        def __iter__(self):
            for chunk in (b"123456", b"78901", b"never-read"):
                yielded_chunks.append(chunk)
                yield chunk

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            stream=ObservedStream(),
        )

    with pytest.raises(FetchFailed) as caught:
        fetch_with_handler(handler, limits=FetchLimits(max_response_bytes=10))

    assert caught.value.code is FetchFailureCode.RESPONSE_TOO_LARGE
    assert yielded_chunks == [b"123456", b"78901"]


def test_timeout_and_network_errors_are_machine_readable() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def network_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed", request=request)

    with pytest.raises(FetchFailed) as timeout:
        fetch_with_handler(timeout_handler)
    with pytest.raises(FetchFailed) as network:
        fetch_with_handler(network_handler)

    assert timeout.value.code is FetchFailureCode.TIMEOUT
    assert network.value.code is FetchFailureCode.NETWORK_ERROR


def test_http_errors_and_redirects_without_location_are_explicit() -> None:
    def http_error_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503, headers={"Content-Type": "text/html"})

    def missing_location_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(302)

    with pytest.raises(FetchFailed) as http_error:
        fetch_with_handler(http_error_handler)
    with pytest.raises(FetchFailed) as missing_location:
        fetch_with_handler(missing_location_handler)

    assert http_error.value.code is FetchFailureCode.HTTP_ERROR
    assert missing_location.value.code is FetchFailureCode.MISSING_REDIRECT_LOCATION
