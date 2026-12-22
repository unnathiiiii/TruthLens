# Truthlens

## About this project
Final-year major project, B.Tech in Artificial Intelligence & Machine Learning,
East Point College of Engineering and Technology, under the guidance of Dr Emilin Shyni C (2026–27).

## Team
Unnathi S, Tanishka Maru, D Pragathi and Vishnu C S

Finds hallucinations in text answers and image descriptions, and shows the results in a dashboard.

| Screen | What it does |
|---|---|
| **Text check (TL-01)** | Asks the question again several times, then checks every sentence of your answer against those resamples with an NLI model. Optional reference passage for a second check. |
| **Vision check (TL-02)** | Splits the description into visual claims. Each claim is verified by the vision model (several passes) and by CLIP (claim vs. a deliberately wrong caption), then fused. |
| **Compare models (TL-03)** | Sends one prompt to up to 3 Groq models. Scores each for self-consistency and for agreement with the others. |
| **Overview** | Totals, risk mix and every past check (click a row to reopen it). Stored in `data/history.db`. |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # then paste your GROQ_API_KEY
python server.py            # opens http://127.0.0.1:8000
```

First start downloads DeBERTa (~700 MB) and CLIP (~600 MB). The pill at the top right shows loading progress.
Text and vision checks work as soon as it says **Engine ready**.

No key or downloads yet? `python tests/fake_backend.py` runs the same UI on stand-in models. It is labelled
**Demo mode** and its results are not real detections.

## How the scores work

- **Consistency**: 1 minus how often the resamples contradict the answer (P(contradict) plus a small weight on "neutral").
- **Evidence alignment**: the strongest entailment any single source (resample, your passage, or another model's answer) gives each sentence, averaged.
- **Risk**: LOW < 0.25 <= MEDIUM < 0.5 <= HIGH. One badly contradicted sentence is enough to raise it.
- **Vision**: per claim, `(1 - w) * vision-model doubt + w * CLIP doubt`, with CLIP down-weighted for counts, actions and relations. Adjust in *Advanced*.
- **Compare**: agreement is not truth. Models can be consistently wrong together.

These thresholds and weights are heuristics (top of `engine.py`). 

## Tests

```bash
pip install pytest httpx
python -m pytest tests -q
```
The suite uses stand-in models, so it needs no key, no downloads and no torch.

## If something fails

The UI shows the reason. Common ones: `GROQ_API_KEY` missing or wrong; Groq rate limit (lower the resample
count); a model ID your key can't use (set `LLM_MODEL_NAME` / `VLM_MODEL_NAME`, see console.groq.com/docs/models);
NLI/CLIP couldn't download (check your connection, then restart).
