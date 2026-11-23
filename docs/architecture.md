# Nibble architecture

## Overview

```mermaid
flowchart LR
    subgraph Browser["Browser (React SPA)"]
        UI[Pages: Analyze · Compare · History · About]
        Canvas["MaskCanvas<br/>(photo + mask compositing)"]
        LS[(localStorage<br/>history, theme)]
        UI --> Canvas
        UI <--> LS
    end

    subgraph API["FastAPI backend"]
        R[Routers<br/>/api/health · /models · /predict · /compare · /history]
        V[Upload validation<br/>type · size · decode · EXIF]
        REG[ModelRegistry<br/>loaded once at startup]
        INF[Inference pipeline]
        CAL[Calorie module<br/>plate → scale → grams → kcal]
        DB[(food_db.json<br/>104 classes)]
        R --> V --> INF
        R --> REG
        INF --> REG
        INF --> CAL --> DB
    end

    W[(weights/<br/>*.pth · metrics.json)] --> REG
    UI -- "multipart image (VITE_API_URL)" --> R
    R -- "JSON: items, kcal, mask PNG, assumptions" --> UI
```

## Request flow: `POST /api/predict`

```mermaid
sequenceDiagram
    participant U as User
    participant FE as React app
    participant API as FastAPI
    participant REG as ModelRegistry
    participant ML as Segmenter (Torch or demo)
    participant CAL as calories.py

    U->>FE: pick / drop / capture photo
    FE->>FE: validate type and size, preview
    FE->>API: multipart file + model + plate_diameter_cm
    API->>API: validate (415/413/400/422), EXIF transpose, cap at 1600 px
    API->>CAL: detect_plate(image)
    API->>REG: get(model)
    REG-->>API: TorchSegmenter or DemoSegmenter
    API->>ML: predict(image, plate)
    ML-->>API: labels HxW, confidence HxW
    API->>API: drop classes < 0.5 %, render RGBA mask + overlay
    API->>CAL: scale, area → grams → kcal per class
    API-->>FE: PredictResponse (+ assumptions, demo_mode)
    FE->>FE: canvas overlay, legend, table, donut
    FE->>FE: save downscaled copy to history
```

## Backend modules

| Module | Responsibility |
| --- | --- |
| `app/main.py` | App factory, CORS, routers. The lifespan loads the food DB and model registry **once**. |
| `app/core/config.py` | All settings from `NIBBLE_*` env vars (pydantic-settings). |
| `app/api/deps.py` | Registry dependency and upload validation (MIME, decoded format, size, empty/corrupt). |
| `app/api/predict.py` | `/predict` and `/compare`. CPU-bound work runs in a thread pool. `/compare` shares one plate detection across models so the comparison is fair. |
| `app/api/history.py` | In-memory log of the last 20 analyses (summaries only). |
| `app/ml/architectures.py` | `UNet` (milesial layout), `AttentionUNet` (smp encoder + attention gates), `smp.DeepLabV3Plus`. |
| `app/ml/registry.py` | Builds each model, loads weights tolerantly, falls back to demo mode with a reason, tracks a rolling inference-time average. |
| `app/ml/inference.py` | Decode → resize to `input_size` → ImageNet normalisation → `inference_mode` → upsample → argmax → items, PNGs, assumptions. |
| `app/ml/demo_model.py` | Colour-clustering stand-in (LAB k-means, plate/background removal, nearest food prototype). |
| `app/nutrition/calories.py` | Food DB loader, plate detection (Hough → ellipse), scale, per-item grams and kcal. |
| `app/nutrition/food_db.json` | Class id → name, category, kcal/100 g, thickness, density, colour, aliases. |

### Key design decisions

1. **Never crash on weights.** Each model resolves independently to "loaded" or "demo" at
   startup. The reason is exposed by `/api/health`, so a wrong `NIBBLE_NUM_CLASSES` is easy to
   spot.
2. **Memory-safe full-resolution argmax.** Upsampling 104 logit channels to a 12 MP photo
   would need several GB. The pipeline caps the working size at 1600 px. It then upsamples
   only the classes that win somewhere at model resolution, plus one logsumexp channel, so
   confidences are still true softmax probabilities.
3. **Client-side compositing.** The server returns an RGBA mask with unique colours per class.
   The browser blends it on a `<canvas>`, which allows live opacity and one-class highlighting
   without another request. History stores a downscaled photo and a pixel-exact mask
   (nearest-neighbour), not the overlay.
4. **Transparent estimation.** Every number-affecting assumption is returned as text and shown
   in the UI.

## Frontend structure

```
frontend/src/
├── api/client.ts          typed fetch wrappers, ApiError → friendly messages
├── components/            Layout, Logo, UploadDropzone, ModelSelector, MaskCanvas,
│                          ResultsView, results (table/legend/total), CalorieDonut,
│                          MetricsPanel, DemoBanner, Spinner
├── hooks/                 useHealth (context), useHistory (localStorage), useTheme, useImageFile
├── lib/                   image helpers (validation, downscale), formatting, response → view
├── pages/                 AnalyzePage, ComparePage, HistoryPage, AboutPage
└── types/api.ts           response types shared by everything
```

Compare, History, About and the charts are lazy-loaded, so the first page on a phone downloads
about 92 kB of gzipped JavaScript.

## Deployment

```mermaid
flowchart LR
    B[Browser] -- ":8080" --> N["frontend container<br/>nginx + built SPA"]
    B -- ":8000 (VITE_API_URL)" --> A["backend container<br/>uvicorn + CPU torch"]
    A --- V[("./backend/weights<br/>read-only volume")]
```
