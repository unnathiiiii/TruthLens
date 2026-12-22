"""
check_setup.py -- run this first if anything looks stuck:

    python check_setup.py

Walks through every dependency one step at a time, in the foreground, so you can
see download progress bars and exactly which step is slow or failing. Stop the
server first (Ctrl+C) so the two don't download the same model at once.
"""
import importlib
import os
import sys
import time

import numpy as np
from PIL import Image

failures = []


def run(n: int, title: str, fn, hint: str = ""):
    print(f"\n[{n}] {title}", flush=True)
    t0 = time.time()
    try:
        detail = fn()
        print(f"    PASS ({time.time() - t0:.1f}s){' - ' + detail if detail else ''}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"    FAIL ({time.time() - t0:.1f}s): {exc}", flush=True)
        if hint:
            print(f"    Hint: {hint}", flush=True)
        failures.append(title)
        return False


def check_packages():
    missing, versions = [], []
    for mod in ("fastapi", "uvicorn", "multipart", "groq", "dotenv", "numpy", "PIL",
                "torch", "transformers", "sentencepiece", "google.protobuf"):
        try:
            m = importlib.import_module(mod)
            versions.append(f"{mod} {getattr(m, '__version__', '')}".strip())
        except Exception:  # noqa: BLE001
            missing.append(mod)
    if missing:
        raise RuntimeError("missing: " + ", ".join(missing))
    return ", ".join(versions[-3:]) + " ..."


import engine  # noqa: E402  (after the basic imports so a missing package gives a clear message)


def check_key():
    if not engine.groq_configured():
        raise RuntimeError("GROQ_API_KEY is not set (create a .env file next to server.py)")
    models = [m["id"] for m in engine.list_models()]
    if not models:
        raise RuntimeError("Groq returned no models")
    notes = []
    for label, name in (("LLM_MODEL_NAME", engine.LLM_MODEL_NAME), ("VLM_MODEL_NAME", engine.VLM_MODEL_NAME)):
        if name not in models:
            notes.append(f"{label}={name} is NOT in your key's model list")
    print("    Models on your key: " + ", ".join(models), flush=True)
    return f"{len(models)} models available" + ("; " + "; ".join(notes) if notes else "")


def check_llm():
    reply = engine.chat([{"role": "user", "content": "Reply with the single word OK."}],
                        model=engine.LLM_MODEL_NAME, temperature=0, max_tokens=200)
    return f"{engine.LLM_MODEL_NAME} replied {reply[:40]!r}"


def _ask_about_red_square(model: str) -> str:
    import base64
    from io import BytesIO
    buf = BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    reply = engine.chat(engine._image_message("What colour is this image? One word.", uri),
                        model=model, temperature=0, max_tokens=200)
    if "red" not in reply.lower():
        raise RuntimeError(f"{model} answered {reply[:40]!r} instead of describing a red image")
    return reply


def check_vlm():
    try:
        reply = _ask_about_red_square(engine.VLM_MODEL_NAME)
        return f"{engine.VLM_MODEL_NAME} replied {reply[:40]!r}"
    except Exception as first:  # noqa: BLE001
        print(f"    {engine.VLM_MODEL_NAME} failed. Probing your other models with the same test image...", flush=True)
        others = [m["id"] for m in engine.list_models() if m["id"] != engine.VLM_MODEL_NAME]
        working = []
        for model in others:
            try:
                _ask_about_red_square(model)
                working.append(model)
                print(f"      works: {model}", flush=True)
            except Exception:  # noqa: BLE001
                print(f"      no image support: {model}", flush=True)
        if working:
            raise RuntimeError(f"{first}\n    FIX: these models on your key accept images. Add this line to .env "
                               f"and restart the server:\n        VLM_MODEL_NAME={working[0]}")
        raise RuntimeError(f"{first}\n    None of the {len(others)} other models on your key accept images either, "
                           "so the Vision check isn't available on this key. Text check and Compare still work.")


def check_nli():
    print("    (first run downloads about 700 MB; progress bars appear below)", flush=True)
    nli = engine.NLI()
    p = nli.probs(["The cat is sleeping on the sofa."], ["A cat is asleep."])[0]
    if p[0] < 0.5:
        raise RuntimeError(f"loaded, but gave an odd answer on an easy pair: entail={p[0]:.2f}")
    return f"entail={p[0]:.2f} neutral={p[1]:.2f} contradict={p[2]:.2f} on an easy pair"


def check_clip():
    print("    (first run downloads about 600 MB; progress bars appear below)", flush=True)
    clip = engine.Clip()
    img = Image.fromarray(np.full((64, 64, 3), (200, 30, 30), dtype=np.uint8))
    p = clip.contrast_probs(img, [("a red square", "a green square")])[0]
    return f"CLIP prefers 'red' over 'green' on a red image with p={p:.2f}"


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} in {os.getcwd()}")
    ok = run(1, "Python packages", check_packages, "pip install -r requirements.txt")
    if ok:
        run(2, "Groq API key and model list", check_key,
            "put GROQ_API_KEY=... in .env; get a key at console.groq.com")
        run(3, "Groq text model answers", check_llm,
            "set LLM_MODEL_NAME in .env to a model from console.groq.com/docs/models")
        run(4, "Groq vision model answers", check_vlm,
            "set VLM_MODEL_NAME in .env to a vision-capable model. The text check works without this.")
        run(5, "NLI model downloads and runs", check_nli,
            "check your connection to huggingface.co; on a slow link this step can take several minutes. "
            "The model caches in ~/.cache/huggingface so later runs are fast.")
        run(6, "CLIP downloads and runs", check_clip,
            "only the Vision check needs CLIP; the text check works without it.")
    print("\n" + ("All steps passed. Start the app with: python server.py" if not failures
                  else "Steps that failed: " + "; ".join(failures)))
    sys.exit(1 if failures else 0)
