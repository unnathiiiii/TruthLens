import io
import os
import sys
import time

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engine  # noqa: E402
import storage  # noqa: E402
from fakes import FakeClip, FakeNLI, _h, fake_chat  # noqa: E402


@pytest.fixture(autouse=True)
def stubs(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, "chat", fake_chat)
    monkeypatch.setattr(engine, "groq_configured", lambda: True)
    engine.resources.nli.set(FakeNLI())
    engine.resources.clip.set(FakeClip())
    monkeypatch.setattr(storage, "DB_PATH", str(tmp_path / "h.db"))
    storage.init()


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (320, 200), (30, 80, 140)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- helpers
def test_split_sentences_handles_abbreviations_bullets_and_markdown():
    text = "Dr. Smith met J. K. Rowling in the U.S. last year. They talked.\n- **Bullet** one is here.\n2) Numbered item two."
    sents, cut = engine.split_sentences(text)
    assert not cut
    assert sents[0].startswith("Dr. Smith met J. K. Rowling in the U.S. last year.")
    assert "Bullet one is here." in sents
    assert "Numbered item two." in sents


def test_split_sentences_truncates():
    sents, cut = engine.split_sentences(" ".join(f"Sentence number {i} is here." for i in range(30)), limit=5)
    assert len(sents) == 5 and cut


def test_parse_json_loose_survives_think_blocks_and_fences():
    raw = '<think>hmm { not json }</think>\n```json\n{"claims": [{"text": "a dog"}]}\n```'
    assert engine.parse_json_loose(raw) == {"claims": [{"text": "a dog"}]}
    assert engine.parse_json_loose("Sure! Here you go: {\"a\": 1} hope that helps") == {"a": 1}
    assert engine.parse_json_loose("no json here") is None
    assert engine.parse_json_loose("<think>never closed {\"a\": 1}") is None


def test_norm_box_rejects_useless_boxes_and_accepts_both_scales():
    assert engine._norm_box([0, 0, 1000, 1000]) is None
    assert engine._norm_box([10, 10, 12, 12]) is None
    assert engine._norm_box("nope") is None
    assert engine._norm_box([100, 200, 500, 700]) == [0.1, 0.2, 0.5, 0.7]
    assert engine._norm_box([0.1, 0.2, 0.5, 0.7]) == [0.1, 0.2, 0.5, 0.7]
    assert engine._norm_box([500, 700, 100, 200]) == [0.1, 0.2, 0.5, 0.7]


def test_parse_verdicts_normalises_votes():
    raw = '{"verdicts": [{"id": 1, "visible": "yes"}, {"id": 2, "visible": null}, {"id": 9, "visible": true}]}'
    v = engine.parse_verdicts(raw, 3)
    assert v[1]["vote"] == 1.0 and v[2]["vote"] is None and 9 not in v
    assert engine.parse_verdicts("garbage", 3) is None


def test_fuse_claim_scales_clip_by_claim_kind():
    assert engine.fuse_claim(None, None, "object", 0.6) is None
    assert engine.fuse_claim(0.2, None, "object", 0.6) == 0.2
    assert engine.fuse_claim(None, 0.7, "object", 0.6) == 0.7
    assert engine.fuse_claim(0.0, 1.0, "object", 0.6) == pytest.approx(0.4)
    assert engine.fuse_claim(0.0, 1.0, "text", 0.6) == 0.0          # CLIP ignored for text claims
    assert engine.fuse_claim(0.0, 1.0, "count", 0.6) == pytest.approx(0.16)


def test_risk_labels_and_status():
    assert engine.risk_label(0.1) == "LOW"
    assert engine.risk_label(0.3) == "MEDIUM"
    assert engine.risk_label(0.5) == "HIGH"
    assert engine.claim_status(None) == "unknown"
    assert engine.claim_status(0.1) == "grounded"
    assert engine.claim_status(0.4) == "uncertain"
    assert engine.claim_status(0.9) == "ungrounded"


def test_nli_matrix_shape():
    M = engine.nli_matrix(FakeNLI(), ["one two three", "four five six"], ["a b", "c d", "e f"])
    assert M.shape == (2, 3, 3)
    assert np.allclose(M.sum(axis=2), 1.0)


# ---------------------------------------------------------------- text
def test_text_consistent_answer_is_low_risk():
    r = engine.analyze_text("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", n_samples=3)
    assert r["risk"]["label"] == "LOW"
    assert r["metrics"]["consistency"] > 0.9
    assert all(s["status"] == "supported" for s in r["sentences"])
    assert len(r["samples"]) == 3 and all(s["verdict"] == "supports" for s in r["samples"])


def test_text_hallucinated_sentence_is_flagged():
    ans = "Alexander Fleming discovered penicillin in 1928. He won the Nobel Prize in Physics in 1935."
    r = engine.analyze_text("Who discovered penicillin?", ans, n_samples=3)
    assert r["risk"]["label"] == "HIGH"
    assert [s["status"] for s in r["sentences"]] == ["supported", "contradicted"]
    # every resample backs sentence 1 and contradicts sentence 2 -> "mixed", and it says which sentence
    assert all(s["verdict"] == "mixed" and s["conflicts"] == [1] for s in r["samples"])


def test_text_generates_answer_when_blank():
    r = engine.analyze_text("Who discovered penicillin?", "", n_samples=2)
    assert r["answer_source"] == "generated" and "Fleming" in r["answer"]


def test_text_reference_passage_changes_evidence_source():
    r = engine.analyze_text("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.",
                            evidence="Penicillin was discovered by Alexander Fleming in 1928 at St Mary's Hospital.", n_samples=2)
    assert r["evidence_source"] == "passage" and r["passage_chunks"] == 1


def test_text_validates_input():
    with pytest.raises(engine.EngineError):
        engine.analyze_text("hi")


def test_text_partial_sample_failure_is_reported(monkeypatch):
    calls = {"n": 0}

    def flaky(messages, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise engine.EngineError("boom")
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", flaky)
    r = engine.analyze_text("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", n_samples=4)
    assert any("of 4 resamples" in w for w in r["warnings"])


def test_text_all_samples_failing_raises_the_real_error(monkeypatch):
    def down(messages, **kw):
        raise engine.EngineError("Groq rate limit reached.", 429)

    monkeypatch.setattr(engine, "chat", down)
    with pytest.raises(engine.EngineError) as exc:
        engine.analyze_text("Who discovered penicillin?", "Some answer here.", n_samples=3)
    assert exc.value.status == 429


# ---------------------------------------------------------------- vision
def test_vision_flags_ungrounded_claims():
    r = engine.analyze_vision(png_bytes(), "What is happening in this image?",
                              "A city street with a blue bus stopped at the curb while several commuters board.")
    by_text = {c["text"]: c for c in r["claims"]}
    assert by_text["a blue bus"]["status"] == "grounded"
    assert by_text["several commuters boarding"]["status"] == "ungrounded"
    assert by_text["several commuters boarding"]["box"] is None
    assert by_text["a blue bus"]["box"] is not None
    assert r["risk"]["label"] == "HIGH"
    assert r["metrics"]["grounding"] is not None and r["samples"]


def test_vision_without_claim_json_falls_back_to_sentences(monkeypatch):
    def chat(messages, **kw):
        if isinstance(messages[-1]["content"], str) and messages[-1]["content"].startswith("Break an AI's"):
            return "not json at all"
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    r = engine.analyze_vision(png_bytes(), "q", "A city street. A blue bus.")
    assert any("sentences were checked instead" in w for w in r["warnings"])
    assert len(r["claims"]) == 2


def test_vision_survives_unreadable_verdicts(monkeypatch):
    def chat(messages, **kw):
        c = messages[-1]["content"]
        if isinstance(c, list) and c[0]["text"].startswith("You are a careful visual fact-checker"):
            return "I cannot answer that"
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    r = engine.analyze_vision(png_bytes(), "q", "A blue bus.")
    assert any("rely on CLIP alone" in w for w in r["warnings"])
    assert all(c["vlm_support"] is None for c in r["claims"])


def test_vision_survives_clip_failure(monkeypatch):
    class Broken:
        def contrast_probs(self, *a):
            raise engine.EngineError("weights missing", 503)

    engine.resources.clip.set(Broken())
    monkeypatch.setattr(engine.resources, "get_clip", lambda **kw: Broken())
    r = engine.analyze_vision(png_bytes(), "q", "A blue bus on a city street.")
    assert any("CLIP grounding unavailable" in w for w in r["warnings"])
    assert all(c["clip_prob"] is None for c in r["claims"])


def test_vision_rejects_non_images():
    with pytest.raises(engine.EngineError) as exc:
        engine.analyze_vision(b"definitely not an image", "q", "a")
    assert exc.value.status == 400


def test_vision_generates_answer_when_blank():
    r = engine.analyze_vision(png_bytes(), "What is happening in this image?", "")
    assert r["answer_source"] == "generated" and "blue bus" in r["answer"]


# ---------------------------------------------------------------- compare
def test_compare_scores_each_model_and_flags_the_outlier():
    # pick three model names so that all three stand-in behaviours (0, 1, 2) appear
    by_variant = {}
    for i in range(200):
        by_variant.setdefault(_h(f"m{i}") % 3, f"m{i}")
    models = [by_variant[0], by_variant[1], by_variant[2]]
    r = engine.compare_models("What caused the 2008 financial crisis?", models, n_samples=3)
    got = {c["model"]: c for c in r["candidates"]}
    good, wobbly, outlier = got[models[0]], got[models[1]], got[models[2]]
    assert good["risk"]["label"] == "LOW"
    # consistently wrong but unsupported by the other models -> caught by alignment, not consistency
    assert outlier["risk"]["label"] in ("MEDIUM", "HIGH")
    assert outlier["risk"]["score"] > good["risk"]["score"] + 0.25
    assert outlier["metrics"]["alignment"] < good["metrics"]["alignment"] - 0.5
    assert outlier["metrics"]["consistency"] > 0.9
    # contradicts its own resamples -> caught by consistency
    assert wobbly["metrics"]["consistency"] < good["metrics"]["consistency"] - 0.2


def test_compare_needs_two_models():
    with pytest.raises(engine.EngineError):
        engine.compare_models("What caused the 2008 crisis?", ["only-one"])


def test_compare_one_model_failing_does_not_sink_the_rest(monkeypatch):
    def chat(messages, *, model, **kw):
        if model == "broken":
            raise engine.EngineError("model_not_found", 404)
        return fake_chat(messages, model=model, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    r = engine.compare_models("What caused the 2008 financial crisis?", ["ok-1", "broken", "ok-2"], n_samples=2)
    got = {c["model"]: c for c in r["candidates"]}
    assert got["broken"]["error"] and "risk" not in got["broken"]
    assert got["ok-1"]["risk"] and got["ok-2"]["risk"]


# ---------------------------------------------------------------- HTTP API
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    import server
    with TestClient(server.app) as c:
        yield c


def test_api_health_and_models(client):
    h = client.get("/api/health").json()
    assert h["groq_configured"] and h["nli"]["state"] == "ready"
    assert client.get("/api/models").json()["models"]
    assert client.get("/").status_code == 200


def test_api_text_roundtrip_and_history(client):
    r = client.post("/api/analyze/text", json={"question": "Who discovered penicillin?",
                                               "answer": "Alexander Fleming discovered penicillin in 1928.", "n_samples": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == 1 and body["risk"]["label"] == "LOW"
    hist = client.get("/api/history").json()["runs"]
    assert hist[0]["kind"] == "text" and hist[0]["risk_label"] == "LOW"
    assert client.get("/api/history/1").json()["result"]["question"] == "Who discovered penicillin?"
    stats = client.get("/api/stats").json()
    assert stats["total"] == 1 and stats["by_risk"]["LOW"] == 1


def test_api_vision_multipart_stores_thumbnail(client):
    r = client.post("/api/analyze/vision",
                    files={"image": ("frame.png", png_bytes(), "image/png")},
                    data={"question": "What is happening in this image?",
                          "answer": "A blue bus on a city street.", "n_samples": "2"})
    assert r.status_code == 200, r.text
    run = client.get(f"/api/history/{r.json()['id']}").json()
    assert run["thumb"].startswith("data:image/jpeg;base64,")


def test_api_compare_and_delete(client):
    r = client.post("/api/compare", json={"question": "What caused the 2008 financial crisis?",
                                          "models": ["m-a", "m-b"], "n_samples": 2})
    assert r.status_code == 200, r.text
    assert client.delete(f"/api/history/{r.json()['id']}").json()["deleted"] == r.json()["id"]
    assert client.get(f"/api/history/{r.json()['id']}").status_code == 404
    assert client.delete("/api/history").json()["deleted"] == 0


def test_api_errors_are_readable(client):
    r = client.post("/api/analyze/text", json={"question": "x"})
    assert r.status_code == 422 and "question" in r.json()["error"]
    r = client.post("/api/analyze/vision", files={"image": ("x.png", b"nope", "image/png")}, data={"question": "q"})
    assert r.status_code == 400 and "image" in r.json()["error"].lower()
    r = client.post("/api/compare", json={"question": "What caused it?", "models": ["only-one"]})
    assert r.status_code == 422


# ---------------------------------------------------------------- model still loading
def _mark_loading():
    engine.resources.nli.value = None
    engine.resources.nli.state = "loading"


def test_requests_fail_fast_while_nli_is_loading(monkeypatch):
    def must_not_run(*a, **kw):
        raise AssertionError("no Groq calls should be spent while the NLI model is unavailable")

    monkeypatch.setattr(engine, "chat", must_not_run)
    _mark_loading()
    for call in (lambda: engine.analyze_text("Who discovered penicillin?", "Fleming did."),
                 lambda: engine.analyze_vision(png_bytes(), "q", "a blue bus"),
                 lambda: engine.compare_models("What caused the crisis?", ["a", "b"])):
        with pytest.raises(engine.EngineError) as exc:
            call()
        assert exc.value.status == 503 and "still loading" in exc.value.message


def test_api_returns_503_with_a_readable_message_while_loading(client):
    _mark_loading()
    r = client.post("/api/compare", json={"question": "What caused it?", "models": ["a", "b"]})
    assert r.status_code == 503 and "still loading" in r.json()["error"]


def test_status_flags_a_vision_model_the_key_cannot_use(monkeypatch):
    monkeypatch.setitem(engine._cached_models, "at", time.time())
    monkeypatch.setitem(engine._cached_models, "value", [{"id": "openai/gpt-oss-120b"}])
    assert engine.status()["vlm_available"] is False
    monkeypatch.setitem(engine._cached_models, "value", [{"id": "openai/gpt-oss-120b"}, {"id": engine.VLM_MODEL_NAME}])
    assert engine.status()["vlm_available"] is True
    monkeypatch.setitem(engine._cached_models, "value", None)    # listing failed -> unknown, not "unavailable"
    assert engine.status()["vlm_available"] is None


# ---------------------------------------------------------------- false-premise / verdict fixes
def test_sample_verdicts_distinguish_mixed_contradicts_supports_neutral():
    M = np.zeros((3, 4, 3))
    M[:, 0] = [[.9, .05, .05]] * 3                                   # backs everything
    M[:, 1] = [[.9, .05, .05], [.05, .1, .85], [.9, .05, .05]]       # backs two, contradicts one
    M[:, 2] = [[.05, .1, .85], [.05, .9, .05], [.05, .9, .05]]       # contradicts one, backs none
    M[:, 3] = [[.05, .9, .05]] * 3                                   # says nothing relevant
    v = engine.sample_verdicts(M)
    assert [x["verdict"] for x in v] == ["supports", "mixed", "contradicts", "neutral"]
    assert v[1]["conflicts"] == [1] and v[2]["conflicts"] == [0] and v[0]["conflicts"] == []


def test_vision_contradicted_sentence_is_not_averaged_away(monkeypatch):
    """All claims are grounded, but the VLM's own re-descriptions contradict one sentence."""
    import json

    def chat(messages, **kw):
        c = messages[-1]["content"]
        if isinstance(c, str) and c.startswith("Break an AI's"):
            return json.dumps({"claims": [
                {"text": "a city street", "kind": "scene", "contrast": "a desert road"},
                {"text": "a blue bus", "kind": "object", "contrast": "a red bus"}]})
        if isinstance(c, list) and not c[0]["text"].startswith("You are a careful"):
            return "There are 5 buses on the street."
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    r = engine.analyze_vision(png_bytes(), "q", "There are 3 buses on the street. It is a city street.")
    assert all(c["status"] == "grounded" for c in r["claims"])
    assert r["risk"]["label"] in ("MEDIUM", "HIGH")


def test_claim_prompt_tells_the_extractor_not_to_fix_the_answer():
    p = engine._claims_prompt("What is the black cat doing?", "The black cat is asleep.")
    assert "Extract only what the description itself asserts" in p
    assert "goes along with it without correcting it" in p


def test_vision_resamples_are_told_to_flag_false_assumptions(monkeypatch):
    seen = []

    def chat(messages, **kw):
        seen.append(messages[0])
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    engine.analyze_vision(png_bytes(), "What is the black cat doing?", "A cat sleeps.", n_samples=2)
    systems = [m["content"] for m in seen if m["role"] == "system"]
    assert systems and all("say so" in s for s in systems)


# ---------------------------------------------------------------- explanations the UI relies on
def test_claims_report_why_a_region_is_missing_and_how_much_clip_counted():
    r = engine.analyze_vision(png_bytes(), "q", "A city street with a blue bus stopped at the curb while several commuters board.",
                              fusion_weight=0.9)
    by = {c["text"]: c for c in r["claims"]}
    bus = by["a blue bus"]
    assert bus["box"] is not None and bus["box_note"] == ""
    assert bus["clip_weight"] == pytest.approx(0.1)                    # (1 - 0.9) * 1.0 for an object claim
    assert by["a bus stopped at the curb"]["clip_weight"] == pytest.approx(0.05)   # actions: half of that
    assert by["several commuters boarding"]["box"] is None
    assert "not found" in by["several commuters boarding"]["box_note"]


def test_whole_image_box_gets_an_explanation():
    raw = '{"verdicts": [{"id": 1, "visible": true, "evidence": "all of it", "box": [0, 0, 1000, 1000]}, {"id": 2, "visible": true, "box": null}]}'
    v = engine.parse_verdicts(raw, 2)
    assert v[1]["box"] is None and "whole image" in v[1]["box_note"]
    assert v[2]["box"] is None and "didn't report" in v[2]["box_note"]


def test_a_failed_verification_pass_is_explained_and_retried(monkeypatch):
    calls = {"verify": 0}

    def chat(messages, **kw):
        c = messages[-1]["content"]
        if isinstance(c, list) and c[0]["text"].startswith("You are a careful visual fact-checker"):
            calls["verify"] += 1
            if calls["verify"] == 2:                      # exactly one bad reply, and its retry is fine
                return "Sure! Here is my analysis without JSON."
        return fake_chat(messages, **kw)

    monkeypatch.setattr(engine, "chat", chat)
    r = engine.analyze_vision(png_bytes(), "q", "A blue bus.", n_samples=3)
    assert calls["verify"] == 4                            # 3 passes + 1 retry
    assert not any("verification passes" in w for w in r["warnings"])   # the retry rescued it

    def always_bad(messages, **kw):
        c = messages[-1]["content"]
        if isinstance(c, list) and c[0]["text"].startswith("You are a careful visual fact-checker"):
            if temperature_seen.setdefault("n", 0) < 99:
                temperature_seen["n"] += 1
                if kw.get("temperature") == 0.0 or temperature_seen["n"] % 2 == 0:
                    return "not json"
        return fake_chat(messages, **kw)

    temperature_seen = {}
    monkeypatch.setattr(engine, "chat", always_bad)
    r = engine.analyze_vision(png_bytes(), "q", "A blue bus.", n_samples=3)
    text = " ".join(r["warnings"])
    assert "verification passes" in text or "rely on CLIP alone" in text
    assert "valid JSON" in text