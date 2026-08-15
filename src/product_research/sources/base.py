"""Minimal interface shared by candidate-discovery sources."""

from typing import Protocol

from product_research.fetcher import FetchedPage
from product_research.models import CandidateListing
from product_research.url_policy import HostRule


class CandidateSource(Protocol):
    """Describe a trusted seed and pure candidate discovery for one source."""

    source: str
    seed_url: str
    host_rules: tuple[HostRule, ...]

    def discover_candidates(self, page: FetchedPage) -> tuple[CandidateListing, ...]: ...
