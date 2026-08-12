# Architecture (v2)

```
analyzer/
  domain/       models + ports (SOLID contracts)
  adapters/     CSV, SQLite cache, Keyword/Vertex classifiers, ATS sources
  services/     AnalysisService + InMemoryJobQueue + DI container
  api/          FastAPI (/analyze, /jobs/{id})
app.py          Streamlit UI (thin client)
linkedin_connection_analyzer.py   CLI
```

## Scalability notes
- 10k+ connections: unique-title classification, vectorized groupby, parallel ATS (32 workers), SQLite WAL cache
- Concurrent users: job queue with bounded workers (`ANALYZE_WORKERS`, default 4); FastAPI accepts uploads without blocking
- Multi-machine later: replace `InMemoryJobQueue` with Redis/Celery — same submit/get API

## Extensibility (OCP)
- New classifier → implement `RoleClassifier`, wire in `container.py`
- New hiring source (career page / Crawl4AI) → implement `HiringSource`, append to `CompositeHiringChecker` sources list
- UI/API stay unchanged

## Run
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
# optional API:
uvicorn analyzer.api.main:app --port 8000
```
