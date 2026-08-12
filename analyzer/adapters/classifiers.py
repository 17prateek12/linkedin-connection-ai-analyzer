from __future__ import annotations

from analyzer.domain.constants import ROLE_CATEGORIES


class KeywordRoleClassifier:
    """Deterministic, O(n) title classifier — scales to 10k+ unique titles easily."""

    name = "keyword"

    def classify(self, titles: list[str]) -> dict[str, str]:
        return {t: self._one(t) for t in titles if t}

    def _one(self, title: str) -> str:
        t = title.lower()
        if any(
            k in t
            for k in (
                "talent",
                "recruit",
                " hr",
                "hr ",
                "human resources",
                "people ops",
                "people operations",
                "hiring",
                "sourcer",
                "staffing",
            )
        ) or t in ("hr", "ta"):
            return "HR / Talent Acquisition"
        if any(
            k in t
            for k in (
                "engineer",
                "developer",
                "swe",
                "sde",
                "programmer",
                "architect",
                "devops",
                "qa",
                "data scientist",
                "software",
                "ml ",
                "machine learning",
            )
        ):
            return "Engineering / Technical"
        if any(
            k in t
            for k in (
                "sales",
                "business development",
                "bdm",
                "account exec",
                "partnership",
                "account manager",
            )
        ):
            return "Sales / Business Development"
        if any(k in t for k in ("product manager", "product owner", "designer", "ux", "ui")):
            return "Product / Design"
        if any(
            k in t
            for k in (
                "founder",
                "ceo",
                "coo",
                "cto",
                "cfo",
                "vp ",
                "vice president",
                "director",
                "head of",
                "chief ",
            )
        ):
            return "Leadership / Founder"
        return "Other"


class CachedRoleClassifier:
    """Decorator: cache + optional inner LLM/keyword (Open/Closed)."""

    name = "cached"

    def __init__(self, inner, cache, namespace: str = "roles", batch_size: int = 150):
        self._inner = inner
        self._cache = cache
        self._namespace = namespace
        self._batch_size = batch_size
        self.name = f"cached:{getattr(inner, 'name', 'inner')}"

    def classify(self, titles: list[str]) -> dict[str, str]:
        unique = sorted({t for t in titles if t})
        cached = self._cache.get_many(self._namespace, unique)
        missing = [t for t in unique if t not in cached]
        out = {k: str(v) for k, v in cached.items()}
        if not missing:
            return out

        # Classify in batches so 10k titles stay memory-friendly for LLM backends
        fresh: dict[str, str] = {}
        for i in range(0, len(missing), self._batch_size):
            batch = missing[i : i + self._batch_size]
            fresh.update(self._inner.classify(batch))
        self._cache.set_many(self._namespace, fresh)
        out.update(fresh)
        return out


class FallbackRoleClassifier:
    """Try primary; on failure use secondary (ISP: callers only need RoleClassifier)."""

    name = "fallback"

    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary
        self.name = f"fallback({getattr(primary, 'name', 'p')}|{getattr(secondary, 'name', 's')})"

    def classify(self, titles: list[str]) -> dict[str, str]:
        try:
            return self._primary.classify(titles)
        except Exception:
            return self._secondary.classify(titles)


# Keep ROLE_CATEGORIES import used for documentation / future LLM prompts
__all__ = [
    "KeywordRoleClassifier",
    "CachedRoleClassifier",
    "FallbackRoleClassifier",
    "ROLE_CATEGORIES",
]
