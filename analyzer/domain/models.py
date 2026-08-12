from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class AnalysisOptions:
    """Immutable run config — open for extension via new fields with defaults."""

    use_llm: bool = True
    check_hiring: bool = True
    # None = every company present in the uploaded CSV
    hiring_top_n: int | None = None
    ats_workers: int = 32
    llm_batch_size: int = 150


@dataclass(frozen=True)
class HiringStatus:
    is_hiring: bool | None
    open_roles: int | None
    source: str | None

    @staticmethod
    def unknown() -> HiringStatus:
        return HiringStatus(None, None, None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_hiring": self.is_hiring,
            "open_roles": self.open_roles,
            "source": self.source,
        }


@dataclass
class JobProgress:
    stage: str = "queued"
    current: int = 0
    total: int = 0
    message: str = ""

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(self.current / self.total, 1.0)


@dataclass
class AnalysisJob:
    job_id: str
    state: JobState = JobState.QUEUED
    progress: JobProgress = field(default_factory=JobProgress)
    error: str | None = None
    # Serialized DataFrame records (JSON-safe) when done — keeps API/UI decoupled
    connections_records: list[dict[str, Any]] | None = None
    companies_records: list[dict[str, Any]] | None = None
    row_count: int = 0
    company_count: int = 0
