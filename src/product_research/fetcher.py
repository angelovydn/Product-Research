"""Bounded HTML retrieval after deterministic URL authorization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from typing import Self
from urllib.parse import urljoin

import httpx

from product_research.url_policy import ApprovedURL, URLPolicy

USER_AGENT = "product-research-assessment/0.1 (+bounded-http-client)"
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})


class FetchFailureCode(StrEnum):
    """Machine-readable reasons why bounded retrieval failed."""

    REDIRECT_LIMIT_EXCEEDED = "redirect_limit_exceeded"
    REQUEST_LIMIT_EXCEEDED = "request_limit_exceeded"
    MISSING_REDIRECT_LOCATION = "missing_redirect_location"
    RESPONSE_TOO_LARGE = "response_too_large"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    HTTP_ERROR = "http_error"


class FetchFailed(RuntimeError):
    """A bounded-fetch failure with a stable reason code."""

    def __init__(self, code: FetchFailureCode, url: str, detail: str) -> None:
        self.code = code
        self.url = url
        self.detail = detail
        super().__init__(f"{code.value}: {detail}")


@dataclass(frozen=True, slots=True)
class FetchLimits:
    """Trusted limits applied to every fetch."""

    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 10.0
    write_timeout_seconds: float = 5.0
    pool_timeout_seconds: float = 5.0
    max_redirects: int = 5
    max_requests: int = 6
    max_response_bytes: int = 2_000_000
    accepted_content_types: tuple[str, ...] = ("text/html", "application/xhtml+xml")

    def __post_init__(self) -> None:
        for name in (
            "connect_timeout_seconds",
            "read_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
        ):
            value = getattr(self, name)
            if type(value) is not float:
                raise TypeError(f"{name} must be float")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero")
        for name in ("max_redirects", "max_requests", "max_response_bytes"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be int")
        if self.max_redirects < 0:
            raise ValueError("max_redirects must not be negative")
        if self.max_requests <= 0:
            raise ValueError("max_requests must be greater than zero")
        if self.max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be greater than zero")
        if type(self.accepted_content_types) is not tuple or not self.accepted_content_types:
            raise TypeError("accepted_content_types must be a non-empty tuple")
        normalized_content_types: list[str] = []
        for content_type in self.accepted_content_types:
            if type(content_type) is not str or not content_type.strip():
                raise TypeError("every accepted content type must be a non-blank string")
            normalized_content_types.append(content_type.strip().lower())
        if len(set(normalized_content_types)) != len(normalized_content_types):
            raise ValueError("accepted_content_types must not contain duplicates")
        object.__setattr__(self, "accepted_content_types", tuple(normalized_content_types))


@dataclass(frozen=True, slots=True)
class RedirectHop:
    """One approved response that requested navigation to another URL."""

    source_url: str
    status_code: int
    location: str
    target_url: str


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """Bounded response data for later evidence parsing."""

    final_url: str
    status_code: int
    content_type: str
    body: bytes
    fetched_at: datetime
    redirect_history: tuple[RedirectHop, ...]
    response_size: int
    resolved_addresses: tuple[str, ...]


class SafeFetcher:
    """Fetch approved HTML while reauthorizing every redirect target."""

    def __init__(
        self,
        policy: URLPolicy,
        *,
        limits: FetchLimits | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(policy, URLPolicy):
            raise TypeError("policy must be URLPolicy")
        self._policy = policy
        self._limits = limits or FetchLimits()
        if type(self._limits) is not FetchLimits:
            raise TypeError("limits must be FetchLimits")
        self._timeout = httpx.Timeout(
            connect=self._limits.connect_timeout_seconds,
            read=self._limits.read_timeout_seconds,
            write=self._limits.write_timeout_seconds,
            pool=self._limits.pool_timeout_seconds,
        )
        self._client = httpx.Client(
            transport=transport,
            follow_redirects=False,
            timeout=self._timeout,
            trust_env=False,
        )
        self._clock = clock or (lambda: datetime.now(UTC))
        self._request_count = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the fetcher's bounded HTTP client."""

        self._client.close()

    @property
    def request_count(self) -> int:
        """Return the number of HTTP requests attempted by this fetcher."""

        return self._request_count

    def fetch(self, untrusted_url: str) -> FetchedPage:
        """Authorize and retrieve one bounded HTML response."""

        approved = self._policy.authorize(untrusted_url)
        redirect_history: list[RedirectHop] = []
        request_count = 0

        while True:
            if request_count >= self._limits.max_requests:
                raise FetchFailed(
                    FetchFailureCode.REQUEST_LIMIT_EXCEEDED,
                    approved.url,
                    f"request limit of {self._limits.max_requests} was reached",
                )
            request_count += 1
            self._request_count += 1
            try:
                with self._client.stream(
                    "GET",
                    approved.url,
                    headers={
                        "Accept": "text/html, application/xhtml+xml",
                        "User-Agent": USER_AGENT,
                    },
                    follow_redirects=False,
                    timeout=self._timeout,
                ) as response:
                    if response.status_code in _REDIRECT_STATUS_CODES:
                        approved = self._handle_redirect(
                            approved,
                            response,
                            redirect_history,
                        )
                        continue
                    return self._build_page(approved, response, tuple(redirect_history))
            except httpx.TimeoutException as error:
                raise FetchFailed(
                    FetchFailureCode.TIMEOUT,
                    approved.url,
                    "HTTP request timed out",
                ) from error
            except httpx.HTTPError as error:
                raise FetchFailed(
                    FetchFailureCode.NETWORK_ERROR,
                    approved.url,
                    "HTTP transport failed",
                ) from error

    def _handle_redirect(
        self,
        approved: ApprovedURL,
        response: httpx.Response,
        redirect_history: list[RedirectHop],
    ) -> ApprovedURL:
        if len(redirect_history) >= self._limits.max_redirects:
            raise FetchFailed(
                FetchFailureCode.REDIRECT_LIMIT_EXCEEDED,
                approved.url,
                f"redirect limit of {self._limits.max_redirects} was reached",
            )
        location = response.headers.get("location")
        if location is None or not location.strip():
            raise FetchFailed(
                FetchFailureCode.MISSING_REDIRECT_LOCATION,
                approved.url,
                "redirect response did not include a Location header",
            )

        proposed_target = urljoin(approved.url, location)
        next_approved = self._policy.authorize(proposed_target)
        redirect_history.append(
            RedirectHop(
                source_url=approved.url,
                status_code=response.status_code,
                location=location,
                target_url=next_approved.url,
            )
        )
        return next_approved

    def _build_page(
        self,
        approved: ApprovedURL,
        response: httpx.Response,
        redirect_history: tuple[RedirectHop, ...],
    ) -> FetchedPage:
        if response.status_code >= 400:
            raise FetchFailed(
                FetchFailureCode.HTTP_ERROR,
                approved.url,
                f"HTTP status {response.status_code} is not successful",
            )

        content_type = _media_type(response.headers.get("content-type"))
        if content_type not in self._limits.accepted_content_types:
            raise FetchFailed(
                FetchFailureCode.UNSUPPORTED_CONTENT_TYPE,
                approved.url,
                f"content type {content_type or '<missing>'!r} is not accepted",
            )
        _reject_oversized_content_length(
            response.headers.get("content-length"),
            self._limits.max_response_bytes,
            approved.url,
        )
        body = _read_bounded_body(response, self._limits.max_response_bytes, approved.url)
        fetched_at = self._clock()
        if (
            type(fetched_at) is not datetime
            or fetched_at.tzinfo is None
            or fetched_at.utcoffset() is None
        ):
            raise TypeError("clock must return a timezone-aware datetime")
        return FetchedPage(
            final_url=approved.url,
            status_code=response.status_code,
            content_type=content_type,
            body=body,
            fetched_at=fetched_at,
            redirect_history=redirect_history,
            response_size=len(body),
            resolved_addresses=tuple(str(address) for address in approved.resolved_addresses),
        )


def _media_type(content_type_header: str | None) -> str:
    if content_type_header is None:
        return ""
    return content_type_header.partition(";")[0].strip().lower()


def _reject_oversized_content_length(
    content_length: str | None,
    maximum: int,
    url: str,
) -> None:
    if content_length is None:
        return
    try:
        declared_length = int(content_length)
    except ValueError:
        return
    if declared_length > maximum:
        raise FetchFailed(
            FetchFailureCode.RESPONSE_TOO_LARGE,
            url,
            f"declared response size exceeds {maximum} bytes",
        )


def _read_bounded_body(response: httpx.Response, maximum: int, url: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > maximum:
            raise FetchFailed(
                FetchFailureCode.RESPONSE_TOO_LARGE,
                url,
                f"response body exceeds {maximum} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)
