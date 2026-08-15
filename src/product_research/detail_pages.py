"""Fetch only evaluated candidates selected for detail-page inspection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from product_research.fetcher import FetchedPage, FetchFailed, FetchFailureCode, SafeFetcher
from product_research.models import CandidateListing, VisitDecision
from product_research.url_policy import (
    NavigationFailureCode,
    NavigationRejected,
    URLPolicy,
)


class DetailFetchStage(StrEnum):
    """The boundary at which a selected detail-page attempt failed."""

    AUTHORIZATION = "authorization"
    FETCH = "fetch"


@dataclass(frozen=True, slots=True)
class DetailFetchFailure:
    """A retained URL-policy or bounded-fetch failure."""

    stage: DetailFetchStage
    code: NavigationFailureCode | FetchFailureCode
    url: str
    detail: str


@dataclass(frozen=True, slots=True)
class DetailFetchAttempt:
    """One selected candidate paired with exactly one fetch outcome."""

    candidate: CandidateListing
    page: FetchedPage | None = None
    failure: DetailFetchFailure | None = None

    def __post_init__(self) -> None:
        if type(self.candidate) is not CandidateListing:
            raise TypeError("candidate must be CandidateListing")
        if self.candidate.visit_decision is not VisitDecision.VISIT:
            raise ValueError("candidate must have a VISIT decision")
        if (self.page is None) == (self.failure is None):
            raise ValueError("exactly one of page or failure must be present")
        if self.page is not None and type(self.page) is not FetchedPage:
            raise TypeError("page must be FetchedPage")
        if self.failure is not None and type(self.failure) is not DetailFetchFailure:
            raise TypeError("failure must be DetailFetchFailure")


@dataclass(frozen=True, slots=True)
class DetailFetchBatch:
    """Bounded attempts and VISIT candidates excluded by the local page budget."""

    attempts: tuple[DetailFetchAttempt, ...]
    budget_excluded: tuple[CandidateListing, ...]

    def __post_init__(self) -> None:
        if type(self.attempts) is not tuple or any(
            type(item) is not DetailFetchAttempt for item in self.attempts
        ):
            raise TypeError("attempts must be a tuple of DetailFetchAttempt")
        if type(self.budget_excluded) is not tuple or any(
            type(item) is not CandidateListing for item in self.budget_excluded
        ):
            raise TypeError("budget_excluded must be a tuple of CandidateListing")
        if any(
            candidate.visit_decision is not VisitDecision.VISIT
            for candidate in self.budget_excluded
        ):
            raise ValueError("budget_excluded may contain only VISIT candidates")


def fetch_selected(
    candidates: tuple[CandidateListing, ...],
    policy: URLPolicy,
    fetcher: SafeFetcher,
    *,
    max_pages: int,
) -> DetailFetchBatch:
    """Reauthorize and fetch at most ``max_pages`` VISIT candidates in input order."""

    if type(candidates) is not tuple or any(
        type(candidate) is not CandidateListing for candidate in candidates
    ):
        raise TypeError("candidates must be a tuple of CandidateListing")
    if not isinstance(policy, URLPolicy):
        raise TypeError("policy must be URLPolicy")
    if not isinstance(fetcher, SafeFetcher):
        raise TypeError("fetcher must be SafeFetcher")
    if type(max_pages) is not int:
        raise TypeError("max_pages must be int")
    if max_pages < 0:
        raise ValueError("max_pages must not be negative")

    selected = tuple(
        candidate for candidate in candidates if candidate.visit_decision is VisitDecision.VISIT
    )
    attempts: list[DetailFetchAttempt] = []

    for candidate in selected[:max_pages]:
        try:
            # VISIT is a ranking decision, not a reusable network capability.
            approved = policy.authorize(candidate.url)
        except NavigationRejected as error:
            attempts.append(
                DetailFetchAttempt(
                    candidate=candidate,
                    failure=_navigation_failure(error, DetailFetchStage.AUTHORIZATION),
                )
            )
            continue

        try:
            # SafeFetcher owns request-time authorization and redirect validation too.
            page = fetcher.fetch(approved.url)
        except NavigationRejected as error:
            attempts.append(
                DetailFetchAttempt(
                    candidate=candidate,
                    failure=_navigation_failure(error, DetailFetchStage.FETCH),
                )
            )
        except FetchFailed as error:
            attempts.append(
                DetailFetchAttempt(
                    candidate=candidate,
                    failure=DetailFetchFailure(
                        stage=DetailFetchStage.FETCH,
                        code=error.code,
                        url=error.url,
                        detail=error.detail,
                    ),
                )
            )
        else:
            attempts.append(DetailFetchAttempt(candidate=candidate, page=page))

    return DetailFetchBatch(
        attempts=tuple(attempts),
        budget_excluded=selected[max_pages:],
    )


def _navigation_failure(
    error: NavigationRejected,
    stage: DetailFetchStage,
) -> DetailFetchFailure:
    return DetailFetchFailure(
        stage=stage,
        code=error.code,
        url=error.url,
        detail=error.detail,
    )
