"""Composition root — wire adapters once; swap implementations without touching use-cases."""

from __future__ import annotations

import os
from functools import lru_cache

from analyzer.adapters.cache_sqlite import SqliteKeyValueCache
from analyzer.adapters.classifiers import CachedRoleClassifier, KeywordRoleClassifier
from analyzer.adapters.hiring import (
    AshbySource,
    CompositeHiringChecker,
    GreenhouseSource,
    LeverSource,
)
from analyzer.adapters.vertex_classifier import VertexGeminiRoleClassifier
from analyzer.services.analysis_service import AnalysisService
from analyzer.services.job_queue import InMemoryJobQueue


def build_classifier(use_llm: bool, cache: SqliteKeyValueCache, batch_size: int = 150):
    keyword = KeywordRoleClassifier()
    if not use_llm:
        return CachedRoleClassifier(keyword, cache, batch_size=batch_size)
    primary = VertexGeminiRoleClassifier(
        project=os.environ.get("VERTEX_PROJECT", "healthcare-mf"),
        location=os.environ.get("VERTEX_LOCATION", "global"),
    )
    return CachedRoleClassifier(primary, cache, batch_size=batch_size)


def build_hiring_checker(cache: SqliteKeyValueCache) -> CompositeHiringChecker:
    # OCP: append another HiringSource (e.g. CareerPageCrawler) here later
    return CompositeHiringChecker(
        sources=[GreenhouseSource(), LeverSource(), AshbySource()],
        cache=cache,
    )


@lru_cache(maxsize=1)
def get_cache() -> SqliteKeyValueCache:
    return SqliteKeyValueCache(".cache_analyzer.sqlite3")


@lru_cache(maxsize=1)
def get_job_queue() -> InMemoryJobQueue:
    workers = int(os.environ.get("ANALYZE_WORKERS", "4"))
    return InMemoryJobQueue(max_workers=workers)


def build_analysis_service(use_llm: bool, batch_size: int = 150) -> AnalysisService:
    cache = get_cache()
    return AnalysisService(
        classifier=build_classifier(use_llm, cache, batch_size=batch_size),
        hiring_checker=build_hiring_checker(cache),
    )
