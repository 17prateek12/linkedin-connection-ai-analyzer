"""
FastAPI facade — accepts many concurrent uploads; heavy work runs in job queue.

Run:
  uvicorn analyzer.api.main:app --host 0.0.0.0 --port 8000 --workers 1
(Workers=1 for in-memory queue; use Redis queue later for multi-process.)
"""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from analyzer.adapters.csv_loader import load_connections_from_bytes
from analyzer.domain.models import AnalysisOptions, JobState
from analyzer.services.container import build_analysis_service, get_job_queue

app = FastAPI(title="LinkedIn Connections Analyzer API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _runner(csv_bytes: bytes, options: AnalysisOptions, on_progress):
    df = load_connections_from_bytes(csv_bytes)
    service = build_analysis_service(use_llm=options.use_llm, batch_size=options.llm_batch_size)
    return service.analyze(df, options, progress=on_progress)


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    use_llm: bool = Form(False),
    check_hiring: bool = Form(False),
    ats_workers: int = Form(32),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    # Soft guard for pathological uploads (10k rows is fine; multi-MB exports ok)
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 50MB)")

    options = AnalysisOptions(
        use_llm=use_llm,
        check_hiring=check_hiring,
        hiring_top_n=None,
        ats_workers=max(4, min(ats_workers, 64)),
    )
    job_id = get_job_queue().submit(data, options, _runner)
    return {"job_id": job_id, "status": JobState.QUEUED.value}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job_queue().get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id")
    payload = {
        "job_id": job.job_id,
        "status": job.state.value,
        "progress": {
            "stage": job.progress.stage,
            "current": job.progress.current,
            "total": job.progress.total,
            "fraction": job.progress.fraction,
            "message": job.progress.message,
        },
        "error": job.error,
        "row_count": job.row_count,
        "company_count": job.company_count,
    }
    if job.state == JobState.DONE:
        payload["connections"] = job.connections_records
        payload["companies"] = job.companies_records
    return payload
