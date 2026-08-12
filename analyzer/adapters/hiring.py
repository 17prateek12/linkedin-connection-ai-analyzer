"""Public ATS hiring sources — each implements HiringSource (OCP)."""

from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from analyzer.domain.models import HiringStatus

_thread_local = threading.local()
REQUEST_TIMEOUT = 3


def _session() -> requests.Session:
    if not getattr(_thread_local, "session", None):
        s = requests.Session()
        s.headers.update({"User-Agent": "linkedin-analyzer/2.0"})
        _thread_local.session = s
    return _thread_local.session


def slugify(company: str) -> list[str]:
    base = re.sub(r"[^a-z0-9 ]", "", company.lower())
    base = re.sub(
        r"\b(inc|india|pvt|ltd|llc|technologies|technology|labs|solutions|co|com)\b",
        "",
        base,
    )
    base = re.sub(r"\s+", " ", base).strip()
    if not base:
        return []
    guesses = [base.replace(" ", ""), base.replace(" ", "-")]
    first = base.split(" ")[0]
    if len(first) >= 4:
        guesses.append(first)
    return list(dict.fromkeys(g for g in guesses if g))


class _HttpAtsSource:
    name = "ats"

    def _count(self, url: str) -> int | None:
        raise NotImplementedError

    def open_role_count(self, company: str) -> int | None:
        for slug in slugify(company):
            count = self._count_for_slug(slug)
            if count is not None:
                return count
        return None

    def _count_for_slug(self, slug: str) -> int | None:
        raise NotImplementedError


class GreenhouseSource(_HttpAtsSource):
    name = "greenhouse"

    def _count_for_slug(self, slug: str) -> int | None:
        url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
        try:
            r = _session().get(url, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                return len(r.json().get("jobs", []))
        except (requests.RequestException, ValueError, TypeError):
            return None
        return None


class LeverSource(_HttpAtsSource):
    name = "lever"

    def _count_for_slug(self, slug: str) -> int | None:
        url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
        try:
            r = _session().get(url, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list):
                    return len(data)
        except (requests.RequestException, ValueError, TypeError):
            return None
        return None


class AshbySource(_HttpAtsSource):
    name = "ashby"

    def _count_for_slug(self, slug: str) -> int | None:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
        try:
            r = _session().get(url, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                return len(r.json().get("jobs", []))
        except (requests.RequestException, ValueError, TypeError):
            return None
        return None


class CompositeHiringChecker:
    """
    Fan-out across HiringSource adapters.
    Add Crawl4AI career-page source later without changing AnalysisService.
    """

    def __init__(self, sources: list, cache, namespace: str = "hiring"):
        self._sources = list(sources)
        self._cache = cache
        self._namespace = namespace

    def check_many(
        self,
        companies: list[str],
        *,
        workers: int = 32,
        progress_callback=None,
    ) -> dict[str, HiringStatus]:
        cached = self._cache.get_many(self._namespace, companies)
        results: dict[str, HiringStatus] = {}
        pending: list[str] = []
        for c in companies:
            if c in cached:
                raw = cached[c]
                if isinstance(raw, dict):
                    results[c] = HiringStatus(
                        raw.get("is_hiring"),
                        raw.get("open_roles"),
                        raw.get("source"),
                    )
                else:
                    pending.append(c)
            else:
                pending.append(c)

        total = len(companies)
        done = len(results)
        if progress_callback:
            progress_callback("hiring", done, total)

        if not pending:
            return results

        def probe(company: str) -> tuple[str, HiringStatus]:
            for src in self._sources:
                count = src.open_role_count(company)
                if count is not None:
                    return company, HiringStatus(count > 0, count, src.name)
            return company, HiringStatus.unknown()

        fresh: dict[str, object] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(probe, c): c for c in pending}
            for fut in as_completed(futures):
                company, status = fut.result()
                results[company] = status
                fresh[company] = status.to_dict()
                done += 1
                if progress_callback:
                    progress_callback("hiring", done, total)
                if len(fresh) >= 40:
                    self._cache.set_many(self._namespace, fresh)
                    fresh = {}
        if fresh:
            self._cache.set_many(self._namespace, fresh)
        return results
