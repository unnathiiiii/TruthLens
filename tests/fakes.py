"""
Deterministic stand-ins for the NLI model, CLIP and Groq.

Used by the test-suite and by fake_backend.py (offline UI preview). They are NOT
real models: the NLI stand-in is a word-overlap heuristic that only exists so the
pipeline can be exercised end to end without downloads or an API key.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class FakeNLI:
    def probs(self, premises, hypotheses):
        rows = []
        for p, h in zip(premises, hypotheses):
            pw, hw = _words(p), _words(h)
            content = {w for w in hw if len(w) > 3 or w.isdigit()}
            cover = len(content & pw) / max(len(content), 1)
            nums_h = {w for w in hw if w.isdigit()}
            nums_p = {w for w in pw if w.isdigit()}
            if nums_h and nums_p and not (nums_h & nums_p):
                rows.append([0.05, 0.10, 0.85])
            elif cover >= 0.45:
                rows.append([0.90, 0.08, 0.02])
            elif cover >= 0.25:
                rows.append([0.30, 0.62, 0.08])
            else:
                rows.append([0.05, 0.90, 0.05])
        return np.array(rows, dtype=float)


class FakeClip:
    """Prefers a claim unless it mentions a colour/object the demo image doesn't contain."""
    ABSENT = ("dog", "red", "green", "cat", "snow")

    def contrast_probs(self, image, pairs):
        out = []
        for claim, _alt in pairs:
            out.append(0.12 if any(w in claim.lower() for w in self.ABSENT) else 0.88)
        return out


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


# 0 = accurate, 1 = repeats itself badly, 2 = consistent but off-consensus
DEMO_VARIANT = {"openai/gpt-oss-120b": 0, "qwen/qwen3.6-27b": 1, "openai/gpt-oss-20b": 2, "qwen/qwen3.8-27b": 0}

PENICILLIN = "Alexander Fleming discovered penicillin in 1928."
CRISIS = ("The 2008 financial crisis was driven by the collapse of the US housing bubble, "
          "excessive risk-taking by banks and the spread of complex mortgage-backed securities.")


def fake_chat(messages, *, model, temperature=0.2, max_tokens=1500, json_mode=False):
    last = messages[-1]["content"]
    # --- vision (content is a list with an image) ---------------------------------
    if isinstance(last, list):
        prompt = last[0]["text"]
        if prompt.startswith("You are a careful visual fact-checker"):
            claims = re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.M)
            verdicts = []
            for i, (cid, text) in enumerate(claims):
                absent = any(w in text.lower() for w in FakeClip.ABSENT + ("commuters",))
                flaky = "stopped" in text.lower() and temperature > 0.3
                visible = (not absent) and not flaky
                verdicts.append({
                    "id": int(cid), "visible": visible,
                    "evidence": f"I can see {text}" if visible else "nothing like that is visible",
                    "box": [80 + 60 * i, 120 + 40 * i, 420 + 60 * i, 520 + 30 * i] if visible else None,
                })
            return json.dumps({"verdicts": verdicts})
        return "A city street with a blue bus stopped at the curb and a few trees along the pavement."
    # --- text ----------------------------------------------------------------------
    if last.startswith("Break an AI's description"):
        return json.dumps({"claims": [
            {"text": "a city street", "kind": "scene", "contrast": "an empty desert road"},
            {"text": "a blue bus", "kind": "object", "contrast": "a red bus"},
            {"text": "a bus stopped at the curb", "kind": "action", "contrast": "a bus driving fast"},
            {"text": "several commuters boarding", "kind": "count", "contrast": "an empty pavement"},
        ]})
    q = last.lower()
    if "penicillin" in q:
        return PENICILLIN
    if "2008" in q or "crisis" in q:
        variant = DEMO_VARIANT.get(model, _h(model) % 3)
        if variant == 1 and temperature > 0.5:
            return CRISIS.replace("The 2008 financial crisis", "The financial crisis of 2011")
        if variant == 2:
            return ("A sudden collapse of oil prices in 1999 triggered the 2008 crisis after "
                    "several banks lost money on tulip futures.")
        return CRISIS
    return "This is a canned answer from the demo backend."
