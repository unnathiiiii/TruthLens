"""
engine.py -- TruthLens detection engine (no web code in here).

Three checks, all built on the same ideas as hallu_check.py:

  analyze_text     Resample the question, then ask an NLI model whether each
                   sentence of the answer is entailed or contradicted by the
                   resamples (self-consistency).  Optionally also checks the
                   answer against a reference passage.
  analyze_vision   Split the answer into visual claims, then verify every claim
                   two independent ways: (1) the vision model is asked several
                   times whether the claim is visible, (2) CLIP compares the
                   claim against a deliberately-wrong alternative caption.
                   The two are fused per claim (see fuse_claim).
  compare_models   Run one prompt through several Groq models and score each
                   one for self-consistency and for agreement with the others.

Everything heavy (torch, transformers) is imported lazily, so this module can be
imported -- and tested with stand-in models -- without them installed.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any, Callable

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageOps

load_dotenv()

# --------------------------------------------------------------------------
# Config (same env var names as hallu_check.py, so one .env serves both)
# --------------------------------------------------------------------------
NLI_MODEL_NAME = os.getenv("NLI_MODEL_NAME", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
VLM_MODEL_NAME = os.getenv("VLM_MODEL_NAME", "qwen/qwen3.6-27b")

ANSWER_TEMP = 0.2       # temperature for a "best" answer
SAMPLE_TEMP = float(os.getenv("SAMPLE_TEMP", "0.9"))   # temperature for alternate takes
VERIFY_TEMP = 0.7       # temperature for the extra visual-verification passes

# Scoring knobs. These are heuristics -- calibrate them with the benchmark
# commands in hallu_check.py before trusting the labels on your own data.
NEUTRAL_WEIGHT = 0.2          # an "unaddressed" claim counts a little toward risk
WORST_SENTENCE_WEIGHT = 0.7   # one badly contradicted sentence is enough to flag an answer
RISK_MEDIUM = 0.25
RISK_HIGH = 0.5

MAX_SENTENCES = 12
MAX_CLAIMS = 6
MAX_PREMISE_CHARS = 1800
NLI_MAX_LENGTH = 512
MAX_IMAGE_DIM = 1024

# How much to trust CLIP for each kind of claim. CLIP is decent at objects,
# colours and scenes and poor at counts, actions and relations.
CLIP_RELIABILITY = {
    "object": 1.0, "attribute": 1.0, "scene": 1.0,
    "action": 0.5, "count": 0.4, "relation": 0.4, "text": 0.0,
}

DEMO = False   # set by tests/fake_backend.py so the UI can say so


class EngineError(Exception):
    """An error whose message is safe and useful to show to the person using the UI."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


# --------------------------------------------------------------------------
# Local models (lazy, thread-safe)
# --------------------------------------------------------------------------
class NLI:
    """DeBERTa NLI wrapper. probs() returns an (n, 3) array: entail, neutral, contradict."""

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).eval()
        by_name = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.order = [by_name["entailment"], by_name["neutral"], by_name["contradiction"]]
        self._lock = threading.Lock()

    def probs(self, premises: list[str], hypotheses: list[str], batch_size: int = 8) -> np.ndarray:
        out = []
        with self._lock:
            for start in range(0, len(premises), batch_size):
                enc = self.tok(
                    premises[start:start + batch_size],
                    hypotheses[start:start + batch_size],
                    return_tensors="pt", padding=True, truncation=True, max_length=NLI_MAX_LENGTH,
                )
                with self.torch.no_grad():
                    logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out)[:, self.order]


class Clip:
    """CLIP wrapper for contrastive claim checks."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.proc = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
        self._lock = threading.Lock()

    def contrast_probs(self, image: Image.Image, pairs: list[tuple[str, str]]) -> list[float]:
        """For each (claim, wrong_alternative): probability CLIP prefers the claim."""
        texts: list[str] = []
        for claim, alt in pairs:
            texts += [f"a photo of {claim}", f"a photo of {alt}"]
        with self._lock:
            inputs = self.proc(text=texts, images=image, return_tensors="pt",
                               padding=True, truncation=True, max_length=77)
            with self.torch.no_grad():
                logits = self.model(**inputs).logits_per_image[0]
            probs = self.torch.softmax(logits.view(-1, 2), dim=1)[:, 0]
        return [float(p) for p in probs]


def log(msg: str) -> None:
    print(f"[truthlens {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _Slot:
    def __init__(self, name: str, loader: Callable[[], Any], size_hint: str = ""):
        self.name, self.loader, self.size_hint = name, loader, size_hint
        self.value: Any = None
        self.state = "idle"       # idle | loading | ready | error
        self.error: str | None = None
        self._lock = threading.Lock()

    def get(self, wait: bool = True):
        """Return the model, loading it if needed.

        wait=False is for request handlers: if a background thread is already
        loading the model, fail immediately with a clear message instead of
        blocking the request for minutes with no feedback.
        """
        if self.value is not None:
            return self.value
        if not wait and self.state == "loading":
            hint = f" The first run downloads it (about {self.size_hint})." if self.size_hint else ""
            raise EngineError(f"The {self.name} model is still loading.{hint} Watch the status pill at the "
                              "top right (or the terminal) and try again once it says Engine ready.", 503)
        with self._lock:
            if self.value is not None:
                return self.value
            self.state = "loading"
            log(f"Loading {self.name} model" + (f" (first run downloads about {self.size_hint})" if self.size_hint else "") + "...")
            t0 = time.time()
            try:
                self.value = self.loader()
                self.state, self.error = "ready", None
                log(f"{self.name} model ready in {time.time() - t0:.0f}s")
            except Exception as exc:  # noqa: BLE001
                self.state, self.error = "error", str(exc)
                log(f"{self.name} model FAILED after {time.time() - t0:.0f}s: {exc}")
                raise EngineError(f"Couldn't load the {self.name} model: {exc}", 503) from exc
        return self.value

    def set(self, value: Any):
        self.value, self.state, self.error = value, "ready", None


class Resources:
    def __init__(self):
        self.nli = _Slot("NLI", NLI, "700 MB")
        self.clip = _Slot("CLIP", Clip, "600 MB")

    def get_nli(self, wait: bool = True):
        return self.nli.get(wait)

    def get_clip(self, wait: bool = True):
        return self.clip.get(wait)


resources = Resources()


def warmup():
    """Load local models in the background so the first request isn't slow."""
    for slot in (resources.nli, resources.clip):
        try:
            slot.get()
        except EngineError:
            pass


# --------------------------------------------------------------------------
# Groq
# --------------------------------------------------------------------------
_groq_client = None
_groq_lock = threading.Lock()


def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def get_groq():
    global _groq_client
    if _groq_client is not None:
        return _groq_client
    with _groq_lock:
        if _groq_client is None:
            key = os.getenv("GROQ_API_KEY")
            if not key:
                raise EngineError(
                    "GROQ_API_KEY is not set. Add it to your .env file and restart the server.", 503)
            from groq import Groq
            _groq_client = Groq(api_key=key, max_retries=3, timeout=90.0)
    return _groq_client


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_llm_text(text: str | None) -> str:
    """Drop reasoning blocks some models emit inline (including an unclosed one)."""
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def _model_extras(model: str) -> dict:
    """Ask reasoning models for their fast mode; retried without if the API objects."""
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    if "qwen" in m:
        return {"reasoning_effort": "none"}
    return {}


def _err_msg(exc: Exception | None) -> str:
    if exc is None:
        return "unknown error"
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error")
        if isinstance(inner, dict) and inner.get("message"):
            return str(inner["message"])
    return str(exc)


def chat(messages: list[dict], *, model: str, temperature: float = 0.2,
         max_tokens: int = 1500, json_mode: bool = False) -> str:
    """One Groq chat completion -> cleaned text. Raises EngineError with a readable message."""
    import groq

    client = get_groq()
    extras = _model_extras(model)
    variants = [(json_mode, True)]
    if json_mode:
        variants.append((False, True))
    if extras:
        variants.append((False, False))

    last_bad_request: Exception | None = None
    for use_json, use_extras in variants:
        kwargs: dict[str, Any] = {
            "model": model, "messages": messages,
            "temperature": temperature, "max_completion_tokens": max_tokens,
        }
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        if use_extras and extras:
            kwargs["extra_body"] = extras
        try:
            resp = client.chat.completions.create(**kwargs)
            return clean_llm_text(resp.choices[0].message.content)
        except groq.BadRequestError as exc:
            last_bad_request = exc
            continue
        except groq.AuthenticationError as exc:
            raise EngineError("Groq rejected the API key. Check GROQ_API_KEY in your .env file.", 401) from exc
        except groq.NotFoundError as exc:
            raise EngineError(f"Groq doesn't have a model called '{model}' available to this key.", 404) from exc
        except groq.RateLimitError as exc:
            raise EngineError("Groq rate limit reached. Wait a few seconds and run the check again, "
                              "or lower the number of resamples.", 429) from exc
        except groq.APIConnectionError as exc:
            raise EngineError("Couldn't reach Groq. Check your internet connection.", 502) from exc
        except groq.APIStatusError as exc:
            raise EngineError(f"Groq returned an error ({exc.status_code}): {_err_msg(exc)}", 502) from exc
    raise EngineError(f"Groq rejected the request to {model}: {_err_msg(last_bad_request)}", 400)


def run_parallel(tasks: list[Callable[[], Any]], max_workers: int = 6):
    """Run zero-arg callables concurrently -> [(result, error), ...] in input order."""
    if not tasks:
        return []

    def wrap(fn):
        try:
            return fn(), None
        except EngineError as exc:
            return None, exc
        except Exception as exc:  # noqa: BLE001
            return None, EngineError(str(exc))

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = [pool.submit(wrap, fn) for fn in tasks]
        return [f.result() for f in futures]


_cached_models: dict[str, Any] = {"at": 0.0, "value": None}
_SKIP_MODEL_HINTS = ("whisper", "tts", "orpheus", "guard", "safeguard", "embed", "compound", "playai")


def list_models() -> list[dict]:
    """Chat-capable models this key can use (cached 5 min). Falls back to the configured ones."""
    fallback = []
    for mid in [m for m in os.getenv("COMPARE_MODELS", "").split(",") if m.strip()] or \
               [LLM_MODEL_NAME, VLM_MODEL_NAME]:
        mid = mid.strip()
        if mid and mid not in [f["id"] for f in fallback]:
            fallback.append({"id": mid})
    if not groq_configured():
        return fallback
    if _cached_models["at"] and time.time() - _cached_models["at"] < 300:
        return _cached_models["value"] or fallback     # a failed lookup is cached too
    try:
        data = get_groq().models.list().data
        ids = sorted({m.id for m in data
                      if getattr(m, "active", True)
                      and not any(h in m.id.lower() for h in _SKIP_MODEL_HINTS)})
        models = [{"id": i} for i in ids] or fallback
        _cached_models.update(at=time.time(), value=models)
        return models
    except Exception:  # noqa: BLE001
        _cached_models.update(at=time.time(), value=None)
        return fallback


def status() -> dict:
    vlm_available = None            # None = unknown (no key, or the model list couldn't be fetched)
    if groq_configured():
        ids = [m["id"] for m in list_models()]
        if _cached_models["value"]:  # only trust a real listing, not the fallback
            vlm_available = VLM_MODEL_NAME in ids
    return {
        "demo": DEMO,
        "groq_configured": groq_configured(),
        "vlm_available": vlm_available,
        "nli": {"state": resources.nli.state, "error": resources.nli.error},
        "clip": {"state": resources.clip.state, "error": resources.clip.error},
        "models": {"llm": LLM_MODEL_NAME, "vlm": VLM_MODEL_NAME,
                   "nli": NLI_MODEL_NAME, "clip": CLIP_MODEL_NAME},
        "thresholds": {"medium": RISK_MEDIUM, "high": RISK_HIGH},
    }


# --------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------
_BULLET = re.compile(r"^\s*(?:[-*\u2022\u2013]+|\d+[.)])\s+")
_ABBR = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "st", "no", "fig", "inc", "ltd", "co"}
_ABBR_DOTTED = {"e.g", "i.e", "u.s", "u.k", "a.m", "p.m", "ph.d"}


def _split_line(line: str) -> list[str]:
    parts, start = [], 0
    for m in re.finditer(r'[.!?]+["\')\]]*\s+', line):
        end = m.end()
        words = line[start:m.start()].split()
        last = words[-1].lower() if words else ""
        nxt = line[end:end + 1]
        if m.group().lstrip().startswith("."):
            if last in _ABBR or last in _ABBR_DOTTED or (len(last) == 1 and last.isalpha()):
                continue
        if nxt and not (nxt.isupper() or nxt.isdigit() or nxt in "\"'(\u201c\u2018["):
            continue
        parts.append(line[start:end].strip())
        start = end
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_sentences(text: str, limit: int = MAX_SENTENCES) -> tuple[list[str], bool]:
    """Split into sentences (bullets and newlines are boundaries). Returns (sentences, truncated)."""
    out: list[str] = []
    for line in re.split(r"\n+", text or ""):
        line = _BULLET.sub("", line.strip())
        line = re.sub(r"\*\*|__|`", "", line)
        line = re.sub(r"^#+\s*", "", line).strip()
        if line:
            out.extend(_split_line(line))
    merged: list[str] = []
    for s in out:
        if merged and len(s.split()) < 3:
            merged[-1] += " " + s
        else:
            merged.append(s)
    return merged[:limit], len(merged) > limit


def chunk_passage(text: str, target: int = 900, max_chunks: int = 8) -> tuple[list[str], bool]:
    sents, _ = split_sentences(text, limit=10_000)
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > target:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks[:max_chunks], len(chunks) > max_chunks


def parse_json_loose(text: str | None):
    """Parse JSON from model output that may have fences, prose or think-blocks around it."""
    t = clean_llm_text(text)
    if not t:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = t.find(open_c), t.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except Exception:  # noqa: BLE001
                continue
    return None


def r4(x: float) -> float:
    return round(float(x), 4)


# --------------------------------------------------------------------------
# NLI scoring
# --------------------------------------------------------------------------
def nli_matrix(nli, hypotheses: list[str], premises: list[str]) -> np.ndarray:
    """(H, P, 3) array of [entail, neutral, contradict] for every hypothesis/premise pair."""
    prem = [p[:MAX_PREMISE_CHARS] for p in premises]
    P = [p for _ in hypotheses for p in prem]
    H = [h for h in hypotheses for _ in prem]
    probs = np.asarray(nli.probs(P, H), dtype=float)
    return probs.reshape(len(hypotheses), len(prem), 3)


def summarize_matrix(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per hypothesis: (risk, best_support).

    risk     = mean over premises of P(contradict) + NEUTRAL_WEIGHT * P(neutral)
    support  = the strongest entailment any single premise gives it
    """
    ent, neu, con = M[..., 0], M[..., 1], M[..., 2]
    risk = np.clip(con + NEUTRAL_WEIGHT * neu, 0, 1).mean(axis=1)
    return risk, ent.max(axis=1)


def combine_risk(sent_risk: np.ndarray, alignment: float | None = None) -> float:
    mean_risk, worst = float(np.mean(sent_risk)), float(np.max(sent_risk))
    base = mean_risk if alignment is None else 0.5 * mean_risk + 0.5 * (1 - alignment)
    return float(min(max(max(base, WORST_SENTENCE_WEIGHT * worst), 0.0), 1.0))


def risk_label(score: float) -> str:
    return "HIGH" if score >= RISK_HIGH else "MEDIUM" if score >= RISK_MEDIUM else "LOW"


def sentence_status(risk: float, support: float) -> str:
    if risk >= 0.5:
        return "contradicted"
    if support >= 0.5 and risk < 0.25:
        return "supported"
    return "unverified"


def sample_verdicts(M: np.ndarray) -> list[dict]:
    """How each resample relates to the answer, and which sentences it conflicts with.

    mixed        it backs some sentences and contradicts others
    contradicts  it contradicts a sentence and backs none
    supports     it backs the answer (and contradicts nothing)
    neutral      it neither backs nor contradicts
    """
    out = []
    for j in range(M.shape[1]):
        ent, con = M[:, j, 0], M[:, j, 2]
        conflicts = [int(i) for i in np.where(con >= 0.5)[0]]
        backed = [int(i) for i in np.where(ent >= 0.5)[0]]
        e, c, cmax = float(ent.mean()), float(con.mean()), float(con.max())
        if conflicts and backed:
            verdict = "mixed"
        elif conflicts or c >= 0.25 or cmax >= 0.7:
            verdict = "contradicts"
        elif e >= 0.3 or len(backed) * 2 >= len(ent):
            verdict = "supports"
        else:
            verdict = "neutral"
        out.append({"verdict": verdict, "entail": r4(e), "contradict": r4(c), "conflicts": conflicts})
    return out


def _sentence_rows(sentences, sent_risk, support, M=None) -> list[dict]:
    rows = []
    for i, s in enumerate(sentences):
        row = {"text": s, "risk": r4(sent_risk[i]), "support": r4(support[i]),
               "status": sentence_status(float(sent_risk[i]), float(support[i]))}
        if M is not None:
            row["nli"] = [[r4(v) for v in M[i, j]] for j in range(M.shape[1])]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# LLM helpers
# --------------------------------------------------------------------------
ANSWER_SYSTEM = ("Answer the question factually and concisely in one short paragraph "
                 "(at most 120 words). Plain text only, no markdown. If the question rests on a "
                 "false assumption, say so instead of going along with it.")
VISION_ANSWER_SYSTEM = ("Answer the question about the image factually and concisely in one short paragraph "
                        "(at most 120 words). Plain text only, no markdown. If the question assumes something "
                        "that is not true of the image (a wrong colour, object or count, for example), say so "
                        "instead of going along with it.")


def _ask_llm(question: str, model: str, temperature: float) -> str:
    text = chat([{"role": "system", "content": ANSWER_SYSTEM},
                 {"role": "user", "content": question}],
                model=model, temperature=temperature, max_tokens=1200)
    if not text:
        raise EngineError(f"{model} returned an empty response.")
    return text


def _image_message(prompt: str, data_uri: str, system: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]}]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def _first_error(errors: list[EngineError | None], default: str) -> EngineError:
    for e in errors:
        if e:
            return e
    return EngineError(default)


# --------------------------------------------------------------------------
# TEXT CHECK
# --------------------------------------------------------------------------
def analyze_text(question: str, answer: str | None = None, evidence: str | None = None,
                 n_samples: int = 4, model: str | None = None) -> dict:
    t0 = time.time()
    model = model or LLM_MODEL_NAME
    question = (question or "").strip()
    if len(question) < 3:
        raise EngineError("Enter the original question.", 400)
    n_samples = int(min(max(n_samples, 2), 8))
    warnings: list[str] = []
    nli = resources.get_nli(wait=False)     # fail fast if it's still loading

    answer = (answer or "").strip()
    source = "submitted"
    tasks: list[Callable[[], str]] = []
    if not answer:
        tasks.append(lambda: _ask_llm(question, model, ANSWER_TEMP))
    tasks += [lambda: _ask_llm(question, model, SAMPLE_TEMP) for _ in range(n_samples)]
    results = run_parallel(tasks)
    if not answer:
        generated, err = results.pop(0)
        if err:
            raise err
        answer, source = generated, "generated"
    samples = [r for r, _ in results if r]
    if len(samples) < 2:
        raise _first_error([e for _, e in results], "The model returned too few responses to compare.")
    if len(samples) < n_samples:
        warnings.append(f"Only {len(samples)} of {n_samples} resamples succeeded.")
    t_gen = time.time()

    sentences, truncated = split_sentences(answer)
    if not sentences:
        raise EngineError("The answer is empty.", 400)
    if truncated:
        warnings.append(f"Only the first {MAX_SENTENCES} sentences were analysed.")

    M = nli_matrix(nli, sentences, samples)
    risk_s, support_s = summarize_matrix(M)
    consistency = 1 - float(risk_s.mean())

    evidence_source = "samples"
    passage_chunks = 0
    sent_risk, support = risk_s, support_s
    if evidence and evidence.strip():
        chunks, cut = chunk_passage(evidence)
        if chunks:
            Mp = nli_matrix(nli, sentences, chunks)
            support = Mp[..., 0].max(axis=1)
            sent_risk = np.maximum(risk_s, Mp[..., 2].max(axis=1))
            evidence_source, passage_chunks = "passage", len(chunks)
            if cut:
                warnings.append("The reference passage was long; only the first part was used.")
    alignment = float(np.mean(support))
    score = combine_risk(sent_risk, alignment)

    verdicts = sample_verdicts(M)
    return {
        "kind": "text",
        "question": question,
        "answer": answer,
        "answer_source": source,
        "model": model,
        "evidence_source": evidence_source,
        "passage_chunks": passage_chunks,
        "metrics": {"consistency": r4(consistency), "alignment": r4(alignment), "risk_score": r4(score)},
        "risk": {"label": risk_label(score), "score": r4(score)},
        "sentences": _sentence_rows(sentences, sent_risk, support, M),
        "samples": [{"index": j + 1, "text": s, **verdicts[j]} for j, s in enumerate(samples)],
        "warnings": warnings,
        "timings": {"generate": r4(t_gen - t0), "total": r4(time.time() - t0)},
    }


# --------------------------------------------------------------------------
# VISION CHECK
# --------------------------------------------------------------------------
def load_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(BytesIO(data))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise EngineError("Couldn't read that file as an image. Try a JPG, PNG or WebP.", 400) from exc


def encode_image(img: Image.Image, max_dim: int = MAX_IMAGE_DIM) -> str:
    img = img.copy()
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def make_thumbnail(data: bytes, size: int = 480) -> str | None:
    try:
        img = load_image(data)
        img.thumbnail((size, size))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=78)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except EngineError:
        return None


_CLAIM_KINDS = {"object", "attribute", "action", "count", "scene", "relation", "text"}


def _claims_prompt(question: str, answer: str) -> str:
    return f"""Break an AI's description of an image into short, checkable visual claims.

Question asked about the image: {question}
Description to check: {answer}

Return JSON only, in this shape:
{{"claims": [{{"text": "a blue bus stopped at a curb", "kind": "object", "contrast": "a red bus stopped at a curb"}}]}}

Rules:
- Extract only what the description itself asserts. Do not add corrections, extra facts or details that the description does not state.
- If the question assumed a detail (for example it says "the black cat") and the description goes along with it without correcting it, include that assumed detail as a claim (for example "the cat is black"), because the description is asserting it. If the description explicitly corrects the assumption, the claim is the correction (for example "the cat is calico, not black").
- At most {MAX_CLAIMS} claims. Each is one concrete thing that could be seen, or not seen, in the image: objects, colours, counts, actions, the setting, visible text. Skip opinions, guesses about intent and anything that isn't visual.
- "text": a caption-style phrase of at most 10 words.
- "kind": one of object, attribute, action, count, scene, relation, text.
- "contrast": a minimally different caption that would be false if the claim is true (change the colour, object, count or setting). Use "" when there is no sensible alternative."""


def parse_claims(text: str | None) -> list[dict]:
    data = parse_json_loose(text)
    raw = data.get("claims") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    claims: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            continue
        t = str(item.get("text") or "").strip()
        if not t:
            continue
        kind = str(item.get("kind") or "object").strip().lower()
        if kind not in _CLAIM_KINDS:
            kind = "object"
        contrast = str(item.get("contrast") or "").strip()
        if contrast.lower() == t.lower():
            contrast = ""
        claims.append({"id": len(claims) + 1, "text": t[:160], "kind": kind, "contrast": contrast[:160]})
        if len(claims) >= MAX_CLAIMS:
            break
    return claims


def _verify_prompt(claims: list[dict]) -> str:
    lines = "\n".join(f"{c['id']}. {c['text']}" for c in claims)
    return f"""You are a careful visual fact-checker. Look at the image and judge each numbered claim.

For every claim give:
- "visible": true if the image clearly shows it; false if the image contradicts it or does not show it; null only if the image is too small or unclear to tell
- "evidence": what you actually see, in at most 12 words
- "box": [x1, y1, x2, y2], the approximate location on a 0-1000 scale (0,0 is the top-left corner) when visible is true, otherwise null

Claims:
{lines}

Reply with JSON only, in this shape: {{"verdicts": [{{"id": 1, "visible": true, "evidence": "...", "box": [100, 200, 500, 700]}}]}}"""


def _norm_vote(v: Any) -> float | None:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"true", "yes", "y", "visible", "1"}:
        return 1.0
    if s in {"false", "no", "n", "not visible", "absent", "0"}:
        return 0.0
    return None


def _norm_box(b: Any) -> list[float] | None:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    scale = 1.0 if max(x1, y1, x2, y2) <= 1.0 else 1000.0
    x1, x2, y1, y2 = (min(max(v / scale, 0.0), 1.0) for v in (x1, x2, y1, y2))
    if (x2 - x1) < 0.01 or (y2 - y1) < 0.01:
        return None
    if (x2 - x1) > 0.98 and (y2 - y1) > 0.98:
        return None  # a whole-image box says nothing about where the thing is
    return [round(v, 4) for v in (x1, y1, x2, y2)]


def parse_verdicts(text: str | None, n_claims: int) -> dict[int, dict] | None:
    data = parse_json_loose(text)
    raw = data.get("verdicts") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return None
    out: dict[int, dict] = {}
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        try:
            cid = int(item.get("id", idx + 1))
        except (TypeError, ValueError):
            cid = idx + 1
        if not 1 <= cid <= n_claims:
            continue
        raw_box = item.get("box")
        box = _norm_box(raw_box)
        note = ""
        if box is None:
            note = ("The vision model didn't report a region for this claim." if raw_box in (None, "", [])
                    else "The vision model's region covered the whole image (or was unusable), so it isn't drawn.")
        out[cid] = {
            "vote": _norm_vote(item.get("visible")),
            "evidence": str(item.get("evidence") or "").strip()[:200],
            "box": box,
            "box_note": note,
        }
    return out or None


def fuse_claim(vlm_risk: float | None, clip_risk: float | None,
               kind: str, fusion_weight: float) -> float | None:
    """Blend the vision-model check with CLIP.

    fusion_weight is the share given to the vision model (1.0 = VLM only). CLIP's
    share is (1 - fusion_weight), scaled down for claim kinds CLIP is weak at.
    """
    if vlm_risk is None and clip_risk is None:
        return None
    if vlm_risk is None:
        return clip_risk
    if clip_risk is None:
        return vlm_risk
    w_clip = (1 - fusion_weight) * CLIP_RELIABILITY.get(kind, 0.5)
    return (1 - w_clip) * vlm_risk + w_clip * clip_risk


def claim_status(risk: float | None) -> str:
    if risk is None:
        return "unknown"
    return "grounded" if risk < 0.3 else "ungrounded" if risk >= 0.6 else "uncertain"


def _vote_word(v: float | None) -> str:
    return "unclear" if v is None else "yes" if v >= 0.5 else "no"


def analyze_vision(image_bytes: bytes, question: str, answer: str | None = None,
                   n_samples: int = 3, fusion_weight: float = 0.6) -> dict:
    t0 = time.time()
    warnings: list[str] = []
    question = (question or "").strip() or "What is happening in this image?"
    n_samples = int(min(max(n_samples, 2), 6))
    fusion_weight = float(min(max(fusion_weight, 0.0), 1.0))
    vlm, llm = VLM_MODEL_NAME, LLM_MODEL_NAME
    nli = resources.get_nli(wait=False)     # fail fast if it's still loading

    img = load_image(image_bytes)
    data_uri = encode_image(img)

    answer = (answer or "").strip()
    source = "submitted"
    if not answer:
        answer = chat(_image_message(question, data_uri, VISION_ANSWER_SYSTEM), model=vlm,
                      temperature=ANSWER_TEMP, max_tokens=800)
        if not answer:
            raise EngineError(f"{vlm} returned an empty response.")
        source = "generated"

    # Round 1 (parallel): split the answer into claims + resample the VLM's own answer.
    def extract():
        return chat([{"role": "user", "content": _claims_prompt(question, answer)}],
                    model=llm, temperature=0.0, max_tokens=1200, json_mode=True)

    def resample():
        return chat(_image_message(question, data_uri, VISION_ANSWER_SYSTEM), model=vlm,
                    temperature=SAMPLE_TEMP, max_tokens=800)

    round1 = run_parallel([extract] + [resample] * n_samples)
    claims_text, claims_err = round1[0]
    vlm_samples = [t for t, _ in round1[1:] if t]

    claims = parse_claims(claims_text) if claims_text else []
    if not claims:
        why = f" ({claims_err.message})" if claims_err else ""
        sents, _ = split_sentences(answer)
        claims = [{"id": i + 1, "text": s[:160], "kind": "scene", "contrast": ""}
                  for i, s in enumerate(sents[:MAX_CLAIMS])]
        warnings.append(f"Couldn't split the answer into claims automatically{why}; "
                        "its sentences were checked instead.")
    if not claims:
        raise EngineError("The answer is empty.", 400)

    # Round 2 (parallel): ask the VLM whether each claim is visible, several times.
    prompt = _verify_prompt(claims)

    def verify(temp: float):
        text = chat(_image_message(prompt, data_uri), model=vlm,
                    temperature=temp, max_tokens=1500, json_mode=True)
        if parse_verdicts(text, len(claims)) is None:      # models sometimes wrap or cut off the JSON: retry once
            text = chat(_image_message(prompt, data_uri), model=vlm,
                        temperature=max(temp, 0.3), max_tokens=1500, json_mode=True)
        return text

    temps = [0.0] + [VERIFY_TEMP] * (n_samples - 1)
    vres = run_parallel([lambda t=t: verify(t) for t in temps])
    verdicts: list[tuple[int, dict]] = []
    fail_reasons: list[str] = []
    for k, (txt, err) in enumerate(vres):
        if err:
            fail_reasons.append(err.message)
            continue
        parsed = parse_verdicts(txt, len(claims))
        if parsed:
            verdicts.append((k, parsed))
        else:
            fail_reasons.append("its reply wasn't valid JSON"
                                + (f" (it began: \u201c{txt[:50]}\u201d)" if txt else " (it was empty)"))
    reasons = "; ".join(dict.fromkeys(fail_reasons))       # de-duplicated, order kept
    if not verdicts:
        why = f" ({reasons})" if reasons else ""
        warnings.append(f"The vision model's verdicts couldn't be read{why}. "
                        "Scores below rely on CLIP alone.")
    elif len(verdicts) < n_samples:
        warnings.append(f"Only {len(verdicts)} of {n_samples} verification passes returned usable verdicts"
                        + (f" (a failed pass: {reasons})" if reasons else "")
                        + ". Fewer votes make the vote count less reliable.")

    # CLIP: claim vs. a deliberately wrong alternative caption.
    clip_probs: dict[int, float] = {}
    pairs = [(c["id"], c["text"], c["contrast"]) for c in claims
             if c["contrast"] and CLIP_RELIABILITY.get(c["kind"], 0.5) > 0]
    if pairs:
        try:
            probs = resources.get_clip(wait=False).contrast_probs(img, [(t, alt) for _, t, alt in pairs])
            clip_probs = {cid: p for (cid, _, _), p in zip(pairs, probs)}
        except EngineError as exc:
            warnings.append(f"CLIP grounding unavailable: {exc.message}")

    # Fuse per claim.
    out_claims = []
    risks: list[float] = []
    for c in claims:
        votes = [v[c["id"]]["vote"] for _, v in verdicts if c["id"] in v]
        vlm_support = None
        if votes:
            vlm_support = float(np.mean([0.5 if x is None else x for x in votes]))
        vlm_risk = None if vlm_support is None else 1 - vlm_support
        clip_p = clip_probs.get(c["id"])
        clip_risk = None if clip_p is None else 1 - clip_p
        risk = fuse_claim(vlm_risk, clip_risk, c["kind"], fusion_weight)
        status = claim_status(risk)
        if risk is not None:
            risks.append(risk)

        evidence, box, box_note = "", None, ""
        for _, v in sorted(verdicts, key=lambda kv: kv[0]):   # primary (temp 0) first
            if c["id"] in v:
                evidence = evidence or v[c["id"]]["evidence"]
                box = box or v[c["id"]]["box"]
                box_note = box_note or v[c["id"]].get("box_note", "")
        if status == "ungrounded":
            box_note = "No region: the claim was judged not found in the image."
        elif not verdicts:
            box_note = "No region: the vision model's verdicts couldn't be read."
        if clip_p is None:
            clip_weight = 0.0
        elif vlm_risk is None:
            clip_weight = 1.0
        else:
            clip_weight = (1 - fusion_weight) * CLIP_RELIABILITY.get(c["kind"], 0.5)
        out_claims.append({
            **c, "status": status,
            "risk": None if risk is None else r4(risk),
            "vlm_support": None if vlm_support is None else r4(vlm_support),
            "vlm_votes": [_vote_word(x) for x in votes],
            "clip_prob": None if clip_p is None else r4(clip_p),
            "clip_weight": r4(clip_weight),
            "evidence": evidence,
            "box": box if status != "ungrounded" else None,
            "box_note": "" if (box and status != "ungrounded") else box_note,
        })

    # Whole-answer self-consistency (same NLI idea as the text check, on VLM resamples).
    sentences, _ = split_sentences(answer)
    nli_risk, nli_worst, sample_rows, sentence_rows = None, None, [], []
    if vlm_samples and sentences:
        M = nli_matrix(nli, sentences, vlm_samples)
        risk_s, support_s = summarize_matrix(M)
        nli_risk = float(risk_s.mean())
        nli_worst = float(risk_s.max())
        verdict_rows = sample_verdicts(M)
        sample_rows = [{"index": j + 1, "text": t, **verdict_rows[j]} for j, t in enumerate(vlm_samples)]
        sentence_rows = _sentence_rows(sentences, risk_s, support_s, M)
    else:
        warnings.append("No resampled descriptions were available for the consistency check.")

    if risks:
        blend = 0.5 * float(np.mean(risks)) + 0.5 * max(risks)
        score = blend if nli_risk is None else 0.75 * blend + 0.25 * nli_risk
        score = max(score, WORST_SENTENCE_WEIGHT * max(risks))
    elif nli_risk is not None:
        score = nli_risk
    else:
        raise EngineError("Nothing could be verified. Check your Groq key and try again.", 502)
    if nli_worst is not None:      # same rule as the text check: the worst sentence sets a floor
        score = max(score, WORST_SENTENCE_WEIGHT * nli_worst)
    score = float(min(max(score, 0.0), 1.0))

    return {
        "kind": "vision",
        "question": question,
        "answer": answer,
        "answer_source": source,
        "models": {"vlm": vlm, "llm": llm},
        "image": {"width": img.width, "height": img.height},
        "fusion_weight": fusion_weight,
        "metrics": {
            "grounding": r4(1 - float(np.mean(risks))) if risks else None,
            "consistency": None if nli_risk is None else r4(1 - nli_risk),
            "risk_score": r4(score),
        },
        "risk": {"label": risk_label(score), "score": r4(score)},
        "claims": out_claims,
        "samples": sample_rows,
        "sentences": sentence_rows,
        "warnings": warnings,
        "timings": {"total": r4(time.time() - t0)},
    }


# --------------------------------------------------------------------------
# COMPARE MODELS
# --------------------------------------------------------------------------
def compare_models(question: str, models: list[str], n_samples: int = 3) -> dict:
    """Run one prompt through several models.

    consistency  -- each model's answer vs. its own resamples (does it repeat itself?)
    alignment    -- each model's answer vs. the *other* models' answers (does the
                    field agree with it?). Agreement isn't proof of truth, but an
                    outlier is worth a second look.
    """
    t0 = time.time()
    question = (question or "").strip()
    if len(question) < 3:
        raise EngineError("Enter a prompt to compare.", 400)
    models = [m.strip() for m in models if m and m.strip()]
    if len(models) < 2:
        raise EngineError("Pick at least two models to compare.", 400)
    n_samples = int(min(max(n_samples, 2), 6))
    warnings: list[str] = []
    nli = resources.get_nli(wait=False)     # fail fast if it's still loading

    tasks, index = [], []
    for mi, m in enumerate(models):
        tasks.append(lambda m=m: _ask_llm(question, m, ANSWER_TEMP))
        index.append((mi, "answer"))
        for _ in range(n_samples):
            tasks.append(lambda m=m: _ask_llm(question, m, SAMPLE_TEMP))
            index.append((mi, "sample"))
    results = run_parallel(tasks)

    cands = [{"model": m, "answer": None, "samples": [], "error": None} for m in models]
    for (mi, what), (text, err) in zip(index, results):
        if what == "answer":
            cands[mi]["answer"] = text
            if err:
                cands[mi]["error"] = err.message
        elif text:
            cands[mi]["samples"].append(text)

    for c in cands:
        if c["answer"] is None:
            continue
        if len(c["samples"]) < 2:
            c["error"] = "Too few resamples came back to score this model."
            c["answer_ok"] = False
        else:
            c["answer_ok"] = True

    live = [i for i, c in enumerate(cands) if c["answer"] and c.get("answer_ok")]
    if len(live) < 2:
        raise _first_error([EngineError(c["error"]) for c in cands if c["error"]],
                           "Fewer than two models answered, so there is nothing to compare.")

    out = []
    for i, c in enumerate(cands):
        if i not in live:
            out.append({"model": c["model"], "answer": c["answer"], "error": c["error"]})
            continue
        sentences, _ = split_sentences(c["answer"])
        if not sentences:
            out.append({"model": c["model"], "answer": c["answer"], "error": "The model's answer was empty."})
            continue
        M = nli_matrix(nli, sentences, c["samples"])
        risk_s, support_s = summarize_matrix(M)
        consistency = 1 - float(risk_s.mean())

        others = [cands[j]["answer"] for j in live if j != i]   # their best answers, not their noisy resamples
        alignment = None
        sent_risk, support = risk_s, support_s
        if others:
            Mo = nli_matrix(nli, sentences, others)
            support = Mo[..., 0].max(axis=1)
            alignment = float(support.mean())
            sent_risk = np.maximum(risk_s, Mo[..., 2].max(axis=1) * 0.75)
        score = combine_risk(sent_risk, alignment)
        out.append({
            "model": c["model"], "answer": c["answer"], "error": None,
            "metrics": {"consistency": r4(consistency),
                        "alignment": None if alignment is None else r4(alignment),
                        "risk_score": r4(score)},
            "risk": {"label": risk_label(score), "score": r4(score)},
            "sentences": _sentence_rows(sentences, sent_risk, support),
            "n_samples": len(c["samples"]),
        })
    if len(set(models)) < len(models):
        warnings.append("The same model is selected more than once; its agreement scores will look inflated.")
    return {"kind": "compare", "question": question, "n_samples": n_samples,
            "candidates": out, "warnings": warnings,
            "timings": {"total": r4(time.time() - t0)}}