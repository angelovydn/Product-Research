"""Deterministic authorization boundary for untrusted navigation targets."""

from __future__ import annotations

import re
import socket
from dataclasses import dataclass
from enum import StrEnum
from ipaddress import IPv4Address, IPv6Address, ip_address
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

IPAddress = IPv4Address | IPv6Address

_SUPPORTED_SCHEMES = frozenset({"http", "https"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_FIXTURE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class NavigationFailureCode(StrEnum):
    """Machine-readable reasons why a URL did not gain network authority."""

    INVALID_URL = "invalid_url"
    UNSUPPORTED_SCHEME = "unsupported_scheme"
    SCHEME_NOT_ALLOWED = "scheme_not_allowed"
    CREDENTIALS_IN_URL = "credentials_in_url"
    HOST_NOT_ALLOWED = "host_not_allowed"
    PORT_NOT_ALLOWED = "port_not_allowed"
    DNS_FAILURE = "dns_failure"
    UNSAFE_RESOLVED_ADDRESS = "unsafe_resolved_address"


class NavigationRejected(ValueError):
    """A URL-policy rejection with a stable reason code."""

    def __init__(self, code: NavigationFailureCode, url: str, detail: str) -> None:
        self.code = code
        self.url = url
        self.detail = detail
        super().__init__(f"{code.value}: {detail}")


class Resolver(Protocol):
    """Resolve a hostname into every address a transport might select."""

    def resolve(self, hostname: str, port: int) -> tuple[str, ...]: ...


class SystemResolver:
    """Resolve stream addresses through the operating system resolver."""

    def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        results = socket.getaddrinfo(
            hostname,
            port,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
        addresses: list[str] = []
        seen: set[str] = set()
        for result in results:
            raw_address = result[4][0].split("%", maxsplit=1)[0]
            address = str(ip_address(raw_address))
            if address not in seen:
                addresses.append(address)
                seen.add(address)
        return tuple(addresses)


@dataclass(frozen=True, slots=True)
class HostRule:
    """Trusted configuration describing one authorized source hostname."""

    hostname: str
    allow_subdomains: bool = False
    allowed_schemes: tuple[str, ...] = ("https",)
    allowed_ports: tuple[int, ...] = (443,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hostname", _canonical_hostname(self.hostname))
        if type(self.allow_subdomains) is not bool:
            raise TypeError("allow_subdomains must be bool")
        _validate_tuple(self.allowed_schemes, str, "allowed_schemes")
        if not self.allowed_schemes:
            raise ValueError("allowed_schemes must not be empty")
        normalized_schemes = tuple(scheme.lower() for scheme in self.allowed_schemes)
        if any(scheme not in _SUPPORTED_SCHEMES for scheme in normalized_schemes):
            raise ValueError("allowed_schemes may contain only http and https")
        if len(set(normalized_schemes)) != len(normalized_schemes):
            raise ValueError("allowed_schemes must not contain duplicates")
        object.__setattr__(self, "allowed_schemes", normalized_schemes)

        _validate_tuple(self.allowed_ports, int, "allowed_ports")
        if not self.allowed_ports:
            raise ValueError("allowed_ports must not be empty")
        if any(not 1 <= port <= 65535 for port in self.allowed_ports):
            raise ValueError("allowed_ports must be between 1 and 65535")
        if len(set(self.allowed_ports)) != len(self.allowed_ports):
            raise ValueError("allowed_ports must not contain duplicates")

    def matches(self, hostname: str) -> bool:
        """Match an exact host or a dot-delimited subdomain when configured."""

        return hostname == self.hostname or (
            self.allow_subdomains and hostname.endswith(f".{self.hostname}")
        )


@dataclass(frozen=True, slots=True)
class ApprovedURL:
    """A canonical URL authorized for one immediate request."""

    url: str
    scheme: str
    hostname: str
    port: int
    resolved_addresses: tuple[IPAddress, ...]


class URLPolicy:
    """Authorize URLs using syntax, source rules, DNS, and address classification."""

    def __init__(
        self,
        rules: tuple[HostRule, ...],
        *,
        resolver: Resolver | None = None,
        _fixture_loopback_port: int | None = None,
    ) -> None:
        _validate_tuple(rules, HostRule, "rules")
        if not rules:
            raise ValueError("rules must contain at least one authorized host")
        if _fixture_loopback_port is not None:
            _validate_port(_fixture_loopback_port, "fixture_loopback_port")
        self._rules = rules
        self._resolver = resolver or SystemResolver()
        self._fixture_loopback_port = _fixture_loopback_port

    @classmethod
    def for_local_fixture(
        cls,
        port: int,
        *,
        resolver: Resolver | None = None,
    ) -> URLPolicy:
        """Build an explicit HTTP policy limited to loopback test fixtures on one port."""

        _validate_port(port, "port")
        rules = tuple(
            HostRule(host, allowed_schemes=("http",), allowed_ports=(port,))
            for host in sorted(_FIXTURE_HOSTS)
        )
        return cls(rules, resolver=resolver, _fixture_loopback_port=port)

    def authorize(self, url: str) -> ApprovedURL:
        """Return a canonical approved target or raise ``NavigationRejected``."""

        _validate_untrusted_url_text(url)
        reported_url = _reported_url(url)
        try:
            parsed = urlsplit(url)
            scheme = parsed.scheme.lower()
            hostname_text = parsed.hostname
            explicit_port = parsed.port
            has_embedded_credentials = parsed.username is not None or parsed.password is not None
        except (UnicodeError, ValueError) as error:
            raise NavigationRejected(
                NavigationFailureCode.INVALID_URL,
                reported_url,
                "URL syntax is malformed",
            ) from error

        if scheme not in _SUPPORTED_SCHEMES:
            raise NavigationRejected(
                NavigationFailureCode.UNSUPPORTED_SCHEME,
                reported_url,
                f"scheme {scheme or '<missing>'!r} is unsupported",
            )
        if parsed.netloc.endswith(":"):
            raise NavigationRejected(
                NavigationFailureCode.INVALID_URL,
                reported_url,
                "port is empty",
            )
        if has_embedded_credentials:
            raise NavigationRejected(
                NavigationFailureCode.CREDENTIALS_IN_URL,
                reported_url,
                "embedded URL credentials are forbidden",
            )
        if hostname_text is None:
            raise NavigationRejected(
                NavigationFailureCode.INVALID_URL,
                reported_url,
                "an absolute URL with a hostname is required",
            )
        try:
            hostname = _canonical_hostname(hostname_text)
        except (UnicodeError, ValueError) as error:
            raise NavigationRejected(
                NavigationFailureCode.INVALID_URL,
                reported_url,
                "hostname is malformed",
            ) from error

        matching_rules = tuple(rule for rule in self._rules if rule.matches(hostname))
        if not matching_rules:
            raise NavigationRejected(
                NavigationFailureCode.HOST_NOT_ALLOWED,
                reported_url,
                f"hostname {hostname!r} is not authorized",
            )
        scheme_rules = tuple(rule for rule in matching_rules if scheme in rule.allowed_schemes)
        if not scheme_rules:
            raise NavigationRejected(
                NavigationFailureCode.SCHEME_NOT_ALLOWED,
                reported_url,
                f"scheme {scheme!r} is not authorized for {hostname!r}",
            )

        port = explicit_port if explicit_port is not None else _DEFAULT_PORTS[scheme]
        if not any(port in rule.allowed_ports for rule in scheme_rules):
            raise NavigationRejected(
                NavigationFailureCode.PORT_NOT_ALLOWED,
                reported_url,
                f"port {port} is not authorized for {hostname!r}",
            )

        addresses = self._resolve_addresses(hostname, port, reported_url)
        for address in addresses:
            if not self._address_is_allowed_in_fixture(hostname, port, address) and not _is_global(
                address
            ):
                raise NavigationRejected(
                    NavigationFailureCode.UNSAFE_RESOLVED_ADDRESS,
                    reported_url,
                    f"resolved address {address} is not globally routable",
                )

        canonical_url = _canonical_url(parsed.path, parsed.query, scheme, hostname, port)
        return ApprovedURL(
            url=canonical_url,
            scheme=scheme,
            hostname=hostname,
            port=port,
            resolved_addresses=addresses,
        )

    def _resolve_addresses(
        self,
        hostname: str,
        port: int,
        original_url: str,
    ) -> tuple[IPAddress, ...]:
        literal_address = _parse_ip_literal(hostname)
        if literal_address is not None:
            return (literal_address,)

        try:
            raw_addresses = self._resolver.resolve(hostname, port)
            addresses = tuple(
                dict.fromkeys(
                    ip_address(address.split("%", maxsplit=1)[0]) for address in raw_addresses
                )
            )
        except (OSError, UnicodeError, ValueError) as error:
            raise NavigationRejected(
                NavigationFailureCode.DNS_FAILURE,
                original_url,
                f"DNS resolution failed for {hostname!r}",
            ) from error
        if not addresses:
            raise NavigationRejected(
                NavigationFailureCode.DNS_FAILURE,
                original_url,
                f"DNS returned no addresses for {hostname!r}",
            )
        return addresses

    def _address_is_allowed_in_fixture(
        self,
        hostname: str,
        port: int,
        address: IPAddress,
    ) -> bool:
        return (
            self._fixture_loopback_port == port
            and hostname in _FIXTURE_HOSTS
            and address.is_loopback
        )


def _validate_untrusted_url_text(url: object) -> None:
    if type(url) is not str:
        raise TypeError("url must be str")
    if not url:
        raise NavigationRejected(
            NavigationFailureCode.INVALID_URL,
            url,
            "URL must not be empty",
        )
    if any(ord(character) <= 0x20 or ord(character) == 0x7F for character in url):
        raise NavigationRejected(
            NavigationFailureCode.INVALID_URL,
            _reported_url(url),
            "URL contains whitespace or control characters",
        )


def _reported_url(url: str) -> str:
    """Strip credentials and fragments before a rejected URL leaves the boundary."""

    try:
        parsed = urlsplit(url)
    except (UnicodeError, ValueError):
        return "<invalid-url>"
    netloc = parsed.netloc.rsplit("@", maxsplit=1)[-1]
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))


def _canonical_hostname(hostname: object) -> str:
    if type(hostname) is not str or not hostname:
        raise ValueError("hostname must be a non-empty string")
    if "%" in hostname:
        raise ValueError("scoped or percent-encoded hostnames are not supported")
    without_root_dot = hostname.removesuffix(".")
    literal_address = _parse_ip_literal(without_root_dot)
    if literal_address is not None:
        return str(literal_address)

    ascii_hostname = without_root_dot.encode("idna").decode("ascii").lower()
    if len(ascii_hostname) > 253:
        raise ValueError("hostname is too long")
    labels = ascii_hostname.split(".")
    if any(not _DNS_LABEL.fullmatch(label) for label in labels):
        raise ValueError("hostname has an invalid DNS label")
    return ascii_hostname


def _canonical_url(path: str, query: str, scheme: str, hostname: str, port: int) -> str:
    literal_address = _parse_ip_literal(hostname)
    rendered_host = f"[{hostname}]" if isinstance(literal_address, IPv6Address) else hostname
    default_port = _DEFAULT_PORTS[scheme]
    netloc = rendered_host if port == default_port else f"{rendered_host}:{port}"
    return urlunsplit((scheme, netloc, path or "/", query, ""))


def _parse_ip_literal(hostname: str) -> IPAddress | None:
    try:
        return ip_address(hostname)
    except ValueError:
        return None


def _is_global(address: IPAddress) -> bool:
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_global
    return address.is_global


def _validate_port(port: object, name: str) -> None:
    if type(port) is not int:
        raise TypeError(f"{name} must be int")
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be between 1 and 65535")


def _validate_tuple(value: object, item_type: type, name: str) -> None:
    if type(value) is not tuple:
        raise TypeError(f"{name} must be tuple")
    if any(type(item) is not item_type for item in value):
        raise TypeError(f"every {name} item must be {item_type.__name__}")
