# Sprint 1: Backend, inference and calorie module

| | |
| --- | --- |
| **Dates** | Tue 24 Nov – Wed 25 Nov 2026 (2 days) |
| **Sprint goal** | Upload a food photo to the API and get back a mask, detected items and a calorie estimate from any of the three models, even with no trained weights. |
| **Committed** | 30 points |
| **Completed** | _fill in at review_ |

## Selected stories

| ID    | Story                                   | Points |
| ----- | --------------------------------------- | -----: |
| NB-01 | Segmentation inference API              |      8 |
| NB-02 | Load models once, any checkpoint format |      5 |
| NB-03 | Calorie estimation from the mask        |      8 |
| NB-04 | Nutrition table for all 103 classes     |      5 |
| NB-05 | Upload validation and clear errors      |      3 |
| NB-06 | Health and model-info endpoints         |      1 |
|       | **Total**                               | **30** |

## Tasks

| Story | Task | Est. (h) | Status |
| --- | --- | ---: | --- |
| — | Scaffold FastAPI app, settings via env vars (pydantic-settings), ruff/black config | 1 | Done |
| NB-02 | U-Net builder (milesial layer names), Attention U-Net (smp encoder + attention gates), DeepLabV3+ (smp) | 3 | Done |
| NB-02 | Flexible checkpoint loader (`state_dict` / `model_state_dict` / pickled module, prefix stripping) | 1.5 | Done |
| NB-02 | Model registry loaded once in the app lifespan, with per-model demo reason | 1.5 | Done |
| NB-01 | Preprocess → `inference_mode` → upsample logits → argmax, with < 0.5 % noise filter | 2 | Done |
| NB-01 | Memory-safe upsampling (only present classes plus a logsumexp channel for true softmax confidence) | 1 | Done |
| NB-01 | Render RGBA mask and 50 % overlay PNGs (base64) | 1 | Done |
| NB-03 | Plate detection: Hough circle, then ellipse fallback | 2 | Done |
| NB-03 | Scale → area → grams → kcal, plus assumptions text | 1.5 | Done |
| NB-04 | Build `food_db.json` (104 ids, categories, USDA-style kcal, Indian aliases, unique colours) | 2 | Done |
| NB-05 | Upload validation (MIME + decoded format, 10 MB, empty/corrupt, EXIF rotation, downscale) | 1.5 | Done |
| NB-06 | `/api/health`, `/api/models` (reads `weights/metrics.json`) | 0.5 | Done |
| NB-13* | Demo segmenter pulled forward as a technical enabler so the API is testable without weights | 2 | Done |
| — | Pytest suite: API, validation, calorie maths, checkpoint loading | 3 | Done |

\* NB-13 is formally a Sprint 2 story. Its backend half was built early because Sprint 1's
acceptance tests could not run without it.

## Sprint-specific Definition of Done

- The team-wide [Definition of Done](definition-of-done.md).
- `curl -F file=@plate.jpg -F model=deeplabv3plus localhost:8000/api/predict` returns a valid
  response in demo mode.
- Coverage ≥ 70 % on `app/nutrition` and `app/api`.

## Burndown

Remaining story points at the end of each day. "Ideal" is a straight line. Fill in "Actual"
during the daily stand-up.

| Day | Date   | Ideal | Actual |
| --- | ------ | ----: | -----: |
| 0   | 24 Nov |    30 |     30 |
| 1   | 24 Nov |    15 |        |
| 2   | 25 Nov |     0 |        |

## Review notes

- Demo: _what was shown_
- Stories accepted: _list_
- Carried over: _list, with reason_
