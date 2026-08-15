import socket
from collections.abc import Mapping

import pytest

from product_research.url_policy import (
    HostRule,
    NavigationFailureCode,
    NavigationRejected,
    URLPolicy,
)

PUBLIC_V4 = "93.184.216.34"
PUBLIC_V6 = "2606:2800:220:1:248:1893:25c8:1946"


class FakeResolver:
    def __init__(self, answers: Mapping[str, tuple[str, ...] | Exception]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, int]] = []

    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        self.calls.append((hostname, port))
        answer = self.answers[hostname]
        if isinstance(answer, Exception):
            raise answer
        return answer


def live_policy(*, resolver: FakeResolver | None = None) -> URLPolicy:
    return URLPolicy(
        (
            HostRule("allowed.example"),
            HostRule("example.com", allow_subdomains=True),
        ),
        resolver=resolver
        or FakeResolver(
            {
                "allowed.example": (PUBLIC_V4,),
                "example.com": (PUBLIC_V4,),
                "shop.example.com": (PUBLIC_V4,),
            }
        ),
    )


def assert_rejected(
    policy: URLPolicy,
    url: str,
    expected_code: NavigationFailureCode,
) -> NavigationRejected:
    with pytest.raises(NavigationRejected) as caught:
        policy.authorize(url)
    assert caught.value.code is expected_code
    return caught.value


def test_authorized_https_url_is_canonical_and_fragment_free() -> None:
    resolver = FakeResolver({"allowed.example": (PUBLIC_V4, PUBLIC_V6)})
    approved = URLPolicy(
        (HostRule("Allowed.Example."),),
        resolver=resolver,
    ).authorize("HTTPS://Allowed.Example:443/catalog?q=1#seller-fragment")

    assert approved.url == "https://allowed.example/catalog?q=1"
    assert approved.hostname == "allowed.example"
    assert approved.port == 443
    assert tuple(str(address) for address in approved.resolved_addresses) == (
        PUBLIC_V4,
        PUBLIC_V6,
    )
    assert resolver.calls == [("allowed.example", 443)]


@pytest.mark.parametrize("scheme", ["file", "data", "ftp", "gopher", "javascript", "blob"])
def test_unsupported_schemes_are_rejected(scheme: str) -> None:
    assert_rejected(
        live_policy(),
        f"{scheme}://allowed.example/resource",
        NavigationFailureCode.UNSUPPORTED_SCHEME,
    )


def test_http_requires_an_explicit_source_rule() -> None:
    assert_rejected(
        live_policy(),
        "http://allowed.example/",
        NavigationFailureCode.SCHEME_NOT_ALLOWED,
    )
    policy = URLPolicy(
        (HostRule("allowed.example", allowed_schemes=("http",), allowed_ports=(80,)),),
        resolver=FakeResolver({"allowed.example": (PUBLIC_V4,)}),
    )

    assert policy.authorize("http://allowed.example/").scheme == "http"


def test_embedded_credentials_are_rejected() -> None:
    rejection = assert_rejected(
        live_policy(),
        "https://user:password@allowed.example/",
        NavigationFailureCode.CREDENTIALS_IN_URL,
    )

    assert rejection.url == "https://allowed.example/"
    assert "password" not in str(rejection)


@pytest.mark.parametrize(
    "url",
    [
        "https:///missing-host",
        "https://bad_host.example/",
        "https://allowed.example:/",
        "https://allowed.example:invalid/",
        "https://allowed.example/path with spaces",
    ],
)
def test_malformed_urls_are_rejected(url: str) -> None:
    assert_rejected(live_policy(), url, NavigationFailureCode.INVALID_URL)


def test_allowlist_matching_requires_a_hostname_boundary() -> None:
    assert live_policy().authorize("https://shop.example.com/item").hostname == "shop.example.com"
    assert_rejected(
        live_policy(),
        "https://example.com.attacker.test/item",
        NavigationFailureCode.HOST_NOT_ALLOWED,
    )
    assert_rejected(
        live_policy(),
        "https://allowed.example.attacker.test/item",
        NavigationFailureCode.HOST_NOT_ALLOWED,
    )


def test_unconfigured_ports_are_rejected() -> None:
    assert_rejected(
        live_policy(),
        "https://allowed.example:8443/",
        NavigationFailureCode.PORT_NOT_ALLOWED,
    )


@pytest.mark.parametrize(
    ("hostname", "url"),
    [
        ("10.0.0.1", "https://10.0.0.1/"),
        ("127.0.0.1", "https://127.0.0.1/"),
        ("::1", "https://[::1]/"),
        ("169.254.1.2", "https://169.254.1.2/"),
        ("192.168.1.10", "https://192.168.1.10/"),
    ],
)
def test_unsafe_ip_literals_remain_blocked_even_if_the_host_is_configured(
    hostname: str,
    url: str,
) -> None:
    policy = URLPolicy((HostRule(hostname),), resolver=FakeResolver({}))

    assert_rejected(policy, url, NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS)


def test_hostname_resolution_requires_all_answers_to_be_public() -> None:
    private_policy = URLPolicy(
        (HostRule("allowed.example"),),
        resolver=FakeResolver({"allowed.example": ("192.168.0.9",)}),
    )
    mixed_policy = URLPolicy(
        (HostRule("allowed.example"),),
        resolver=FakeResolver({"allowed.example": (PUBLIC_V4, "127.0.0.1")}),
    )

    assert_rejected(
        private_policy,
        "https://allowed.example/",
        NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS,
    )
    assert_rejected(
        mixed_policy,
        "https://allowed.example/",
        NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS,
    )
    assert live_policy().authorize("https://allowed.example/").resolved_addresses


def test_dns_failures_are_machine_readable() -> None:
    policy = URLPolicy(
        (HostRule("allowed.example"),),
        resolver=FakeResolver({"allowed.example": socket.gaierror("not found")}),
    )

    assert_rejected(
        policy,
        "https://allowed.example/",
        NavigationFailureCode.DNS_FAILURE,
    )


def test_loopback_is_available_only_through_explicit_fixture_policy() -> None:
    resolver = FakeResolver({"localhost": ("127.0.0.1", "::1")})
    production_policy = URLPolicy(
        (HostRule("localhost", allowed_schemes=("http",), allowed_ports=(8765,)),),
        resolver=resolver,
    )
    fixture_policy = URLPolicy.for_local_fixture(8765, resolver=resolver)

    assert_rejected(
        production_policy,
        "http://localhost:8765/",
        NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS,
    )
    assert fixture_policy.authorize("http://localhost:8765/").port == 8765
    assert_rejected(
        fixture_policy,
        "http://localhost:8766/",
        NavigationFailureCode.PORT_NOT_ALLOWED,
    )
