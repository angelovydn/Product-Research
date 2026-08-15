"""Pure, deterministic laptop candidate scoring and visit selection."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum
from math import isclose, isfinite

from product_research.models import CandidateListing, ProductQuery, ReasonCode, VisitDecision

_WORDS = re.compile(r"[a-z0-9]+")
_GENERATION = re.compile(r"\b(?:gen(?:eration)?\s*|g)(\d{1,2})\b", re.IGNORECASE)
_RAM_PATTERNS = (
    re.compile(r"\b(\d{1,3})\s*gb\s*(?:of\s*)?(?:ram|memory)\b", re.IGNORECASE),
    re.compile(r"\b(?:ram|memory)\s*:\s*(\d{1,3})\s*gb\b", re.IGNORECASE),
)
_STORAGE_PATTERNS = (
    re.compile(
        r"\b(\d+(?:\.\d+)?)\s*(gb|tb)\s*(?:ssd|hdd|emmc|storage)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ssd|hdd|emmc|storage)\s*:\s*(\d+(?:\.\d+)?)\s*(gb|tb)\b",
        re.IGNORECASE,
    ),
)
_COMMON_BRANDS = frozenset(
    {"acer", "apple", "asus", "dell", "hp", "lenovo", "microsoft", "msi", "razer", "samsung"}
)
_COMMON_FAMILIES = frozenset(
    {
        "aspire",
        "elitebook",
        "ideapad",
        "inspiron",
        "latitude",
        "macbook",
        "probook",
        "thinkpad",
        "vivobook",
    }
)


class MatchFeature(StrEnum):
    """Comparable product signals used by the deterministic score."""

    BRAND = "brand"
    FAMILY = "family"
    MODEL = "model"
    GENERATION = "generation"
    RAM = "ram"
    STORAGE = "storage"


class SignalStatus(StrEnum):
    """How one candidate signal relates to the requested value."""

    EXACT = "exact"
    RELATED = "related"
    MISSING = "missing"
    CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class SimilarityWeights:
    """Identity-first weights whose defaults total one."""

    brand: float = 0.10
    family: float = 0.10
    model: float = 0.35
    generation: float = 0.20
    ram: float = 0.125
    storage: float = 0.125

    def __post_init__(self) -> None:
        values = tuple(getattr(self, feature.value) for feature in MatchFeature)
        if any(type(value) is not float for value in values):
            raise TypeError("every similarity weight must be float")
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("every similarity weight must be finite and greater than zero")
        if not isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("similarity weights must total 1.0")


@dataclass(frozen=True, slots=True)
class MatchingPolicy:
    """Trusted application policy for scores and the future visit budget."""

    minimum_similarity: float = 0.72
    maximum_visits: int = 3
    missing_credit: float = 0.40
    missing_model_credit: float = 0.20
    related_model_credit: float = 0.40
    model_mismatch_cap: float = 0.69
    weights: SimilarityWeights = field(default_factory=SimilarityWeights)

    def __post_init__(self) -> None:
        for name in (
            "minimum_similarity",
            "missing_credit",
            "missing_model_credit",
            "related_model_credit",
            "model_mismatch_cap",
        ):
            value = getattr(self, name)
            if type(value) is not float:
                raise TypeError(f"{name} must be float")
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0.0 and 1.0")
        if type(self.maximum_visits) is not int:
            raise TypeError("maximum_visits must be int")
        if self.maximum_visits < 0:
            raise ValueError("maximum_visits must not be negative")
        if type(self.weights) is not SimilarityWeights:
            raise TypeError("weights must be SimilarityWeights")
        if self.model_mismatch_cap >= self.minimum_similarity:
            raise ValueError("model_mismatch_cap must be below minimum_similarity")


@dataclass(frozen=True, slots=True)
class SignalAssessment:
    """One auditable contribution to a candidate score."""

    feature: MatchFeature
    target_value: str
    candidate_value: str | None
    status: SignalStatus
    weight: float
    contribution: float


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """An evaluated immutable candidate plus its score explanation."""

    rank: int
    discovery_index: int
    candidate: CandidateListing
    signals: tuple[SignalAssessment, ...]

    @property
    def score(self) -> float:
        """Return the model-validated similarity score."""

        assert self.candidate.similarity_score is not None
        return self.candidate.similarity_score


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Deterministically ranked candidate decisions."""

    query: ProductQuery
    policy: MatchingPolicy
    ranked: tuple[RankedCandidate, ...]

    @property
    def candidates(self) -> tuple[CandidateListing, ...]:
        """Return evaluated candidates in rank order."""

        return tuple(item.candidate for item in self.ranked)


@dataclass(frozen=True, slots=True)
class _ScoredCandidate:
    discovery_index: int
    original: CandidateListing
    score: float
    signals: tuple[SignalAssessment, ...]


def select_candidates(
    query: ProductQuery,
    candidates: tuple[CandidateListing, ...],
    *,
    policy: MatchingPolicy | None = None,
) -> SelectionResult:
    """Rank unevaluated candidates and return immutable VISIT/REJECT copies."""

    if type(query) is not ProductQuery:
        raise TypeError("query must be ProductQuery")
    if type(candidates) is not tuple or any(
        type(item) is not CandidateListing for item in candidates
    ):
        raise TypeError("candidates must be a tuple of CandidateListing")
    selected_policy = policy or MatchingPolicy()
    if type(selected_policy) is not MatchingPolicy:
        raise TypeError("policy must be MatchingPolicy")

    scored: list[_ScoredCandidate] = []
    for discovery_index, candidate in enumerate(candidates):
        if candidate.visit_decision is not VisitDecision.NOT_EVALUATED:
            raise ValueError("every input candidate must be unevaluated")
        signals = _assess_signals(query, candidate, selected_policy)
        score = _score(signals, selected_policy)
        scored.append(_ScoredCandidate(discovery_index, candidate, score, signals))

    scored.sort(key=lambda item: (-item.score, item.discovery_index))
    ranked: list[RankedCandidate] = []
    visits_used = 0
    for rank, item in enumerate(scored, start=1):
        model_conflict = any(
            signal.feature is MatchFeature.MODEL and signal.status is SignalStatus.CONFLICT
            for signal in item.signals
        )
        if (
            item.score >= selected_policy.minimum_similarity
            and visits_used < selected_policy.maximum_visits
        ):
            decision = VisitDecision.VISIT
            reasons = (ReasonCode.SIMILARITY_THRESHOLD_MET,)
            visits_used += 1
        elif item.score >= selected_policy.minimum_similarity:
            decision = VisitDecision.REJECT
            reasons = (
                ReasonCode.SIMILARITY_THRESHOLD_MET,
                ReasonCode.VISIT_BUDGET_EXCEEDED,
            )
        else:
            decision = VisitDecision.REJECT
            reasons = (
                (ReasonCode.MODEL_MISMATCH, ReasonCode.SIMILARITY_BELOW_THRESHOLD)
                if model_conflict
                else (ReasonCode.SIMILARITY_BELOW_THRESHOLD,)
            )

        evaluated = replace(
            item.original,
            similarity_score=item.score,
            visit_decision=decision,
            visit_reasons=reasons,
        )
        ranked.append(
            RankedCandidate(
                rank=rank,
                discovery_index=item.discovery_index,
                candidate=evaluated,
                signals=item.signals,
            )
        )

    return SelectionResult(query=query, policy=selected_policy, ranked=tuple(ranked))


def _assess_signals(
    query: ProductQuery,
    candidate: CandidateListing,
    policy: MatchingPolicy,
) -> tuple[SignalAssessment, ...]:
    title = _normalize_text(candidate.listing_title)
    title_tokens = _tokens(title)
    specs_text = " ".join(f"{key}: {value}" for key, value in candidate.listing_specs.items())
    specification_text = _normalize_text(f"{candidate.listing_title} {specs_text}")
    assessments: list[SignalAssessment] = []

    if query.brand is not None:
        assessments.append(
            _phrase_assessment(
                MatchFeature.BRAND,
                query.brand,
                title_tokens,
                policy.weights.brand,
                policy,
                known_values=_COMMON_BRANDS,
            )
        )

    family_tokens = _query_family_tokens(query)
    if family_tokens:
        assessments.append(
            _phrase_assessment(
                MatchFeature.FAMILY,
                " ".join(family_tokens),
                title_tokens,
                policy.weights.family,
                policy,
                known_values=_COMMON_FAMILIES,
            )
        )

    if query.model is not None:
        assessments.append(
            _model_assessment(
                query.model, family_tokens, title_tokens, policy.weights.model, policy
            )
        )

    if query.generation is not None:
        target_generation = _extract_generation(query.generation)
        candidate_generation = _extract_generation(title)
        assessments.append(
            _numeric_assessment(
                MatchFeature.GENERATION,
                target_generation,
                candidate_generation,
                policy.weights.generation,
                policy,
                raw_target=query.generation,
            )
        )

    if query.ram_gb is not None:
        assessments.append(
            _capacity_assessment(
                MatchFeature.RAM,
                query.ram_gb,
                _extract_ram_gb(specification_text),
                policy.weights.ram,
                policy,
            )
        )

    if query.storage_gb is not None:
        assessments.append(
            _capacity_assessment(
                MatchFeature.STORAGE,
                query.storage_gb,
                _extract_storage_gb(specification_text),
                policy.weights.storage,
                policy,
            )
        )

    if not assessments:
        raise ValueError("query must contain at least one structured matching signal")
    return tuple(assessments)


def _phrase_assessment(
    feature: MatchFeature,
    target: str,
    candidate_tokens: tuple[str, ...],
    weight: float,
    policy: MatchingPolicy,
    *,
    known_values: frozenset[str],
) -> SignalAssessment:
    target_tokens = _tokens(target)
    target_value = " ".join(target_tokens)
    if target_tokens and _contains_phrase(candidate_tokens, target_tokens):
        return _assessment(feature, target_value, target_value, SignalStatus.EXACT, weight, 1.0)

    detected_values = known_values.intersection(candidate_tokens)
    detected = min(detected_values) if detected_values else None
    if detected is not None and detected not in target_tokens:
        return _assessment(feature, target_value, detected, SignalStatus.CONFLICT, weight, 0.0)
    return _assessment(
        feature,
        target_value,
        None,
        SignalStatus.MISSING,
        weight,
        policy.missing_credit,
    )


def _model_assessment(
    target: str,
    family_tokens: tuple[str, ...],
    candidate_tokens: tuple[str, ...],
    weight: float,
    policy: MatchingPolicy,
) -> SignalAssessment:
    target_tokens = _tokens(target)
    target_value = " ".join(target_tokens)
    if target_tokens and _contains_phrase(candidate_tokens, target_tokens):
        return _assessment(
            MatchFeature.MODEL,
            target_value,
            target_value,
            SignalStatus.EXACT,
            weight,
            1.0,
        )

    candidate_model = _extract_candidate_model(candidate_tokens, family_tokens)
    if (
        len(target_tokens) == 1
        and candidate_model is not None
        and _models_are_related(target_tokens[0], candidate_model)
    ):
        return _assessment(
            MatchFeature.MODEL,
            target_value,
            candidate_model,
            SignalStatus.RELATED,
            weight,
            policy.related_model_credit,
        )
    if candidate_model is not None:
        return _assessment(
            MatchFeature.MODEL,
            target_value,
            candidate_model,
            SignalStatus.CONFLICT,
            weight,
            0.0,
        )
    return _assessment(
        MatchFeature.MODEL,
        target_value,
        None,
        SignalStatus.MISSING,
        weight,
        policy.missing_model_credit,
    )


def _numeric_assessment(
    feature: MatchFeature,
    target: int | None,
    candidate: int | None,
    weight: float,
    policy: MatchingPolicy,
    *,
    raw_target: str,
) -> SignalAssessment:
    if target is None:
        raise ValueError(f"structured {feature.value} is not understood: {raw_target!r}")
    if candidate is None:
        return _assessment(
            feature,
            str(target),
            None,
            SignalStatus.MISSING,
            weight,
            policy.missing_credit,
        )
    status = SignalStatus.EXACT if candidate == target else SignalStatus.CONFLICT
    return _assessment(
        feature, str(target), str(candidate), status, weight, float(candidate == target)
    )


def _capacity_assessment(
    feature: MatchFeature,
    target: int,
    candidates: tuple[int, ...],
    weight: float,
    policy: MatchingPolicy,
) -> SignalAssessment:
    candidate_value = "/".join(str(value) for value in candidates) or None
    if not candidates:
        return _assessment(
            feature,
            str(target),
            None,
            SignalStatus.MISSING,
            weight,
            policy.missing_credit,
        )
    status = SignalStatus.EXACT if target in candidates else SignalStatus.CONFLICT
    return _assessment(
        feature,
        str(target),
        candidate_value,
        status,
        weight,
        float(status is SignalStatus.EXACT),
    )


def _assessment(
    feature: MatchFeature,
    target_value: str,
    candidate_value: str | None,
    status: SignalStatus,
    weight: float,
    multiplier: float,
) -> SignalAssessment:
    return SignalAssessment(
        feature=feature,
        target_value=target_value,
        candidate_value=candidate_value,
        status=status,
        weight=weight,
        contribution=round(weight * multiplier, 6),
    )


def _score(signals: tuple[SignalAssessment, ...], policy: MatchingPolicy) -> float:
    total_weight = sum(signal.weight for signal in signals)
    score = sum(signal.contribution for signal in signals) / total_weight
    if any(
        signal.feature is MatchFeature.MODEL and signal.status is SignalStatus.CONFLICT
        for signal in signals
    ):
        score = min(score, policy.model_mismatch_cap)
    return round(score, 6)


def _query_family_tokens(query: ProductQuery) -> tuple[str, ...]:
    if query.family is None:
        return ()
    family_tokens = list(_tokens(query.family))
    model_tokens = _tokens(query.model) if query.model is not None else ()
    if model_tokens:
        for index in range(len(family_tokens) - len(model_tokens) + 1):
            if tuple(family_tokens[index : index + len(model_tokens)]) == model_tokens:
                del family_tokens[index : index + len(model_tokens)]
                break
    return tuple(family_tokens)


def _extract_candidate_model(
    candidate_tokens: tuple[str, ...],
    family_tokens: tuple[str, ...],
) -> str | None:
    if family_tokens:
        for index in range(len(candidate_tokens) - len(family_tokens) + 1):
            if candidate_tokens[index : index + len(family_tokens)] == family_tokens:
                following_index = index + len(family_tokens)
                if following_index < len(candidate_tokens):
                    following = candidate_tokens[following_index]
                    if _looks_like_model(following):
                        return following
    return next((token for token in candidate_tokens if _looks_like_model(token)), None)


def _looks_like_model(token: str) -> bool:
    if re.fullmatch(r"(?:g|gen|i|r)\d+", token):
        return False
    if re.fullmatch(r"\d+(?:gb|tb|th)", token):
        return False
    return bool(
        re.fullmatch(r"[a-z]{1,5}\d{1,4}[a-z]{0,3}", token) or re.fullmatch(r"\d{3,5}", token)
    )


def _models_are_related(target: str, candidate: str) -> bool:
    return candidate == f"{target}s" or target == f"{candidate}s"


def _extract_generation(value: str) -> int | None:
    match = _GENERATION.search(_normalize_text(value))
    return int(match.group(1)) if match is not None else None


def _extract_ram_gb(value: str) -> tuple[int, ...]:
    return _unique_in_order(
        int(match.group(1)) for pattern in _RAM_PATTERNS for match in pattern.finditer(value)
    )


def _extract_storage_gb(value: str) -> tuple[int, ...]:
    capacities: list[int] = []
    for pattern in _STORAGE_PATTERNS:
        for match in pattern.finditer(value):
            amount = Decimal(match.group(1))
            if match.group(2).lower() == "tb":
                amount *= 1024
            if amount == amount.to_integral_value():
                capacities.append(int(amount))
    return _unique_in_order(capacities)


def _unique_in_order(values) -> tuple[int, ...]:
    return tuple(dict.fromkeys(values))


def _contains_phrase(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    return any(
        tokens[index : index + len(phrase)] == phrase
        for index in range(len(tokens) - len(phrase) + 1)
    )


def _normalize_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold()


def _tokens(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    return tuple(_WORDS.findall(_normalize_text(value)))
