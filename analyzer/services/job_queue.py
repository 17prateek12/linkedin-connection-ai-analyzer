"""In-memory job queue with bounded workers — swap for Redis/Celery later via same API."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from analyzer.domain.models import AnalysisJob, AnalysisOptions, JobProgress, JobState


class InMemoryJobQueue:
    """
    Handles concurrent users without blocking the API/UI thread.
    max_workers caps parallel heavy analyses (10k-row jobs).
    """

    def __init__(self, max_workers: int = 4):
        self._jobs: dict[str, AnalysisJob] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="analyze")

    def submit(
        self,
        csv_bytes: bytes,
        options: AnalysisOptions,
        runner: Callable[[bytes, AnalysisOptions, Callable], tuple],
    ) -> str:
        job_id = uuid.uuid4().hex
        job = AnalysisJob(job_id=job_id, state=JobState.QUEUED, progress=JobProgress("queued", 0, 1))
        with self._lock:
            self._jobs[job_id] = job

        def _run():
            with self._lock:
                job.state = JobState.RUNNING
                job.progress = JobProgress("running", 0, 1, "Starting")

            def on_progress(stage: str, current: int, total: int):
                with self._lock:
                    job.progress = JobProgress(stage, current, total, stage)

            try:
                connections_df, companies_df = runner(csv_bytes, options, on_progress)
                with self._lock:
                    job.connections_records = connections_df.to_dict(orient="records")
                    job.companies_records = companies_df.to_dict(orient="records")
                    job.row_count = len(connections_df)
                    job.company_count = (
                        int(companies_df["Company"].nunique()) if len(companies_df) else 0
                    )
                    job.state = JobState.DONE
                    job.progress = JobProgress("done", 1, 1, "Complete")
            except Exception as e:
                with self._lock:
                    job.state = JobState.FAILED
                    job.error = str(e)
                    job.progress = JobProgress("failed", 0, 1, str(e))

        self._pool.submit(_run)
        return job_id

    def get(self, job_id: str) -> AnalysisJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            # Return a shallow snapshot-ish view (same object; UI should treat as read-only)
            return job
