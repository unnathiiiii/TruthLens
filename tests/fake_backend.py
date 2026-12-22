"""
Preview the dashboard with no API key and no model downloads:

    python tests/fake_backend.py

Runs the real server and UI, but every model is a canned stand-in, and the UI
says "Demo mode". Results are NOT real detections. History goes to data/demo.db.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("TRUTHLENS_DB", os.path.join(ROOT, "data", "demo.db"))
os.environ["PRELOAD_MODELS"] = "0"

import uvicorn  # noqa: E402

import engine  # noqa: E402
from fakes import FakeClip, FakeNLI, fake_chat  # noqa: E402

DELAY = float(os.getenv("DEMO_DELAY", "0.5"))


def slow_chat(*args, **kwargs):
    time.sleep(DELAY)
    return fake_chat(*args, **kwargs)


engine.DEMO = True
engine.chat = slow_chat
engine.groq_configured = lambda: True
engine.list_models = lambda: [{"id": m} for m in (
    "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b", "qwen/qwen3.8-27b")]
engine.resources.nli.set(FakeNLI())
engine.resources.clip.set(FakeClip())

import server  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(server.app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")), log_level="warning")
