"""
server.py -- TruthLens web app.

    python server.py            # then open http://127.0.0.1:8000

Endpoints (all JSON):
    GET    /api/health                 engine + model status
    GET    /api/models                 chat models your Groq key can use
    POST   /api/analyze/text           text self-consistency check
    POST   /api/analyze/vision         image + description grounding check (multipart)
    POST   /api/compare                same prompt through 2-3 models
    GET    /api/history                recent checks
    GET    /api/history/{id}           one saved check
    DELETE /api/history/{id}           remove one
    DELETE /api/history                clear all
    GET    /api/stats                  dashboard totals
"""
from __future__ import annotations

import os
import threading
import webbrowser
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import engine
import storage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    storage.init()
    if os.getenv("PRELOAD_MODELS", "1") != "0":
        threading.Thread(target=engine.warmup, daemon=True).start()
    yield


app = FastAPI(title="TruthLens", lifespan=lifespan)


@app.exception_handler(engine.EngineError)
async def _engine_error(_, exc: engine.EngineError):
    return JSONResponse({"error": exc.message}, status_code=exc.status)


@app.exception_handler(RequestValidationError)
async def _validation_error(_, exc: RequestValidationError):
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first.get("loc", []) if p != "body") or "request"
    return JSONResponse({"error": f"Check '{field}': {first.get('msg', 'invalid value')}"}, status_code=422)


class TextRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    answer: str | None = Field(default=None, max_length=12000)
    evidence: str | None = Field(default=None, max_length=30000)
    n_samples: int = Field(default=4, ge=2, le=8)


class CompareRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    models: list[str] = Field(min_length=2, max_length=3)
    n_samples: int = Field(default=3, ge=2, le=6)


def _save(kind: str, title: str, result: dict, thumb: str | None = None) -> dict:
    result.update(storage.save_run(kind, title.strip()[:160], result, thumb))
    return result


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return engine.status()


@app.get("/api/models")
def models():
    return {"models": engine.list_models(),
            "defaults": {"llm": engine.LLM_MODEL_NAME, "vlm": engine.VLM_MODEL_NAME}}


@app.post("/api/analyze/text")
def analyze_text(req: TextRequest):
    result = engine.analyze_text(req.question, req.answer, req.evidence, req.n_samples)
    return _save("text", req.question, result)


@app.post("/api/analyze/vision")
def analyze_vision(image: UploadFile = File(...), question: str = Form("What is happening in this image?"),
                   answer: str = Form(""), n_samples: int = Form(3), fusion_weight: float = Form(0.6)):
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise engine.EngineError("No image was received.", 400)
    if len(data) > MAX_UPLOAD_BYTES:
        raise engine.EngineError("That image is larger than 15 MB. Try a smaller one.", 413)
    result = engine.analyze_vision(data, question, answer, n_samples, fusion_weight)
    return _save("vision", question, result, engine.make_thumbnail(data))


@app.post("/api/compare")
def compare(req: CompareRequest):
    result = engine.compare_models(req.question, req.models, req.n_samples)
    return _save("compare", req.question, result)


@app.get("/api/history")
def history(limit: int = Query(50, ge=1, le=200)):
    return {"runs": storage.list_runs(limit)}


@app.get("/api/history/{run_id}")
def history_item(run_id: int):
    run = storage.get_run(run_id)
    if run is None:
        return JSONResponse({"error": "That check no longer exists."}, status_code=404)
    return run


@app.delete("/api/history/{run_id}")
def history_delete(run_id: int):
    if not storage.delete_run(run_id):
        return JSONResponse({"error": "That check no longer exists."}, status_code=404)
    return {"deleted": run_id}


@app.delete("/api/history")
def history_clear():
    return {"deleted": storage.clear()}


@app.get("/api/stats")
def stats():
    return storage.stats()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    if os.getenv("OPEN_BROWSER", "1") != "0":
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="info")
