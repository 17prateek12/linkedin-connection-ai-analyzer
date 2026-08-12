from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class RoleClassifier(Protocol):
    """Classify job titles into role categories (DIP)."""

    name: str

    def classify(self, titles: list[str]) -> dict[str, str]:
        """Return mapping title -> category. May use cache; must be safe for large batches."""
        ...


@runtime_checkable
class HiringSource(Protocol):
    """One ATS / career backend (OCP: add sources without changing orchestrator)."""

    name: str

    def open_role_count(self, company: str) -> int | None:
        """Return open role count if this source knows the company, else None."""
        ...


@runtime_checkable
class KeyValueCache(Protocol):
    def get_many(self, namespace: str, keys: list[str]) -> dict[str, object]:
        ...

    def set_many(self, namespace: str, mapping: dict[str, object]) -> None:
        ...
