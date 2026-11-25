<p align="center">
  <img src="frontend/public/favicon.svg" width="88" alt="Nibble logo: a cookie with a bite taken out" />
</p>

<h1 align="center">nibble</h1>
<p align="center"><strong>Know what you eat.</strong></p>

Nibble is a web app that finds the food in a photo **pixel by pixel**, estimates each portion
and adds up the **calories**. It also compares three segmentation models trained on
FoodSeg103: a baseline **U-Net**, an **Attention U-Net** with a pretrained encoder, and
**DeepLabV3+**.

Built as a solo mini project for **CSET 455 Agile Software Development Lab, Bennett
University**.

## Screenshots

| Analyze | Results | Compare |
| --- | --- | --- |
| _add `docs/screenshots/analyze.png`_ | _add `docs/screenshots/results.png`_ | _add `docs/screenshots/compare.png`_ |

## Features

- 📸 Drag and drop, file picker, or **phone camera** capture
- 🧠 Three models: U-Net, Attention U-Net and DeepLabV3+ (the default is whichever has the best test mIoU)
- 🎨 Mask overlay with an opacity slider. Hover a food to highlight it on the photo
- 🔥 Per-item area, grams, kcal and confidence, a big total and a calorie donut
- 🔍 "How we estimated this": every assumption is listed
- ⚖️ **Compare** page: all three models on one photo, plus a metrics table and charts
- 🕘 **History** of your last 20 analyses (stored in your browser)
- 🧪 **Demo mode**: works end to end with no trained weights
- 🌗 Light and dark mode, mobile first, keyboard and screen-reader friendly

## Architecture

```mermaid
flowchart LR
    FE["React + Vite + TS + Tailwind<br/>(Analyze · Compare · History · About)"]
    API["FastAPI<br/>/api/health · /models · /predict · /compare · /history"]
    REG["ModelRegistry<br/>U-Net · Attention U-Net · DeepLabV3+<br/>(demo fallback)"]
    CAL["Calorie module<br/>plate → px/cm → cm² → g → kcal"]
    DB[("food_db.json<br/>104 FoodSeg103 classes")]
    W[("weights/*.pth<br/>metrics.json")]
    FE -- "multipart image" --> API
    API -- "mask PNG, items, kcal, assumptions" --> FE
    API --> REG
    API --> CAL --> DB
    W --> REG
```

There is more detail, with a sequence diagram, in [docs/architecture.md](docs/architecture.md).

```
nibble/
├── backend/            FastAPI app, ML, nutrition, tests, weights/
├── frontend/           React SPA (src/pages, components, api, hooks, types)
├── docs/               architecture.md, agile/
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Getting started

### Quick start: one command (recommended)

After the one-time setup below (Option B), start everything from the `Nibble` folder with:

```bash
python run.py
```

On Windows you can also just **double-click `start.bat`**. This starts the API and the
website together, waits until both are ready, and opens http://localhost:5173. Press
**Ctrl+C** (or close the window) to stop both. Use `python run.py --no-browser` if you don't
want a browser tab.

### Option A: Docker (one command)

```bash
docker compose up --build
```

- App: http://localhost:8080
- API docs (Swagger): http://localhost:8000/docs

The first build downloads CPU PyTorch, so give it a few minutes. Weights in `backend/weights/`
are mounted read-only, so after adding a `.pth` you only need `docker compose restart
backend`.

### Option B: Local development

**Backend** (Python 3.10+):

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt     # tip: install CPU torch first from https://pytorch.org
uvicorn app.main:app --reload --port 8000
```

**Frontend** (Node 22.22+ or 24):

```bash
cd frontend
npm install
cp .env.example .env.local              # optional: VITE_API_URL=http://127.0.0.1:8000
npm run dev                              # http://localhost:5173
```

### Tests and linting

```bash
# backend
cd backend
pytest --cov=app/nutrition --cov=app/api
ruff check app tests && black --check app tests

# frontend
cd frontend
npm test && npm run lint && npm run format:check && npm run typecheck
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs all of these on every push and
PR. It needs no weights and no GPU.

## Model weights

**Training:** [training/train_nibble.ipynb](training/train_nibble.ipynb) trains each model on
FoodSeg103 on a free Kaggle or Colab GPU (under ~1 hour per model) and writes exactly these
files. See [training/README.md](training/README.md) for step-by-step instructions.

Put your trained checkpoints here:

```
backend/weights/unet.pth
backend/weights/attention_unet.pth
backend/weights/deeplabv3plus.pth
backend/weights/metrics.json          # or metrics_<model>.json per training run (merged)
```

Then check them before starting the server: `python scripts/verify_weights.py` (from
`backend/`). It prints `OK` or the exact mismatching keys for each file.

- A missing file → that model runs in **demo mode** (the UI shows a banner).
  `GET /api/health` says why.
- Accepted formats: a plain `state_dict`, `{"model_state_dict": ...}` (also `state_dict` /
  `model`), `nn.DataParallel` (`module.` prefix), `torch.compile` (`_orig_mod.`), or a
  pickled `torch.save(model)`.
- The architecture must match your training setup. Adjust `NIBBLE_NUM_CLASSES`,
  `NIBBLE_INPUT_SIZE` and the encoder names (see below). There is more detail in
  [backend/weights/README.md](backend/weights/README.md).

`metrics.json` (fractions 0–1; `avg_inference_ms` is optional):

```json
{
  "unet":           { "miou": 0.281, "pixel_acc": 0.742, "avg_inference_ms": 95 },
  "attention_unet": { "miou": 0.364, "pixel_acc": 0.801, "avg_inference_ms": 120 },
  "deeplabv3plus":  { "miou": 0.402, "pixel_acc": 0.823, "avg_inference_ms": 140 }
}
```

The numbers above are only an example of the format. Use your own test-set results.

## Configuration

Backend settings come from environment variables (or `backend/.env`):

| Variable | Default | Description |
| --- | --- | --- |
| `NIBBLE_WEIGHTS_DIR` | `backend/weights` | Checkpoints and `metrics.json` |
| `NIBBLE_NUM_CLASSES` | `104` | FoodSeg103 (103 foods + background) |
| `NIBBLE_INPUT_SIZE` | `256` | Square training resolution (matches the training notebook) |
| `NIBBLE_UNET_INPUT_SIZE` / `NIBBLE_ATTENTION_UNET_INPUT_SIZE` / `NIBBLE_DEEPLAB_INPUT_SIZE` | unset | Per-model override, for a model retrained at another size (e.g. `NIBBLE_DEEPLAB_INPUT_SIZE=512`) |
| `NIBBLE_UNET_BASE_CHANNELS` | `64` | Width of the first U-Net block |
| `NIBBLE_UNET_BILINEAR` | `false` | Bilinear upsampling in U-Net |
| `NIBBLE_ATTENTION_UNET_ENCODER` | `resnet34` | smp encoder for Attention U-Net |
| `NIBBLE_DEEPLAB_ENCODER` | `resnet34` | smp encoder for DeepLabV3+ |
| `NIBBLE_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `NIBBLE_TRUST_CHECKPOINTS` | `true` | Allow full unpickling of `torch.save(model)` files (only for files you trust) |
| `NIBBLE_FORCE_DEMO` | `false` | Ignore weights and always use demo mode |
| `NIBBLE_MAX_UPLOAD_MB` | `10` | Upload limit |
| `NIBBLE_MAX_IMAGE_SIDE` | `1600` | Larger photos are downscaled before processing |
| `NIBBLE_MIN_CLASS_FRACTION` | `0.005` | Drop classes under 0.5 % of pixels |
| `NIBBLE_DEFAULT_PLATE_DIAMETER_CM` | `26` | Assumed plate size |
| `NIBBLE_FALLBACK_IMAGE_WIDTH_CM` | `35` | Assumed photo width when no plate is found |
| `NIBBLE_MAX_TOTAL_KCAL` | `2000` | Per-photo calorie cap (`0` disables) |
| `NIBBLE_WARMUP` | `true` | Run one dummy inference per model at startup |
| `NIBBLE_CORS_ORIGINS` | `http://localhost:5173,…` | Comma-separated allowed origins |

Frontend: `VITE_API_URL` (default `http://127.0.0.1:8000`) is the API base URL, set at build
time. It uses `127.0.0.1` rather than `localhost` because on Windows `localhost` tries IPv6
(`::1`) first, which the API doesn't listen on, adding about 2 s to every request.

## API reference

Interactive docs are at `/docs` when the backend is running.

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/api/health` | – | `status`, `device`, `demo_mode`, per-model `{key, loaded, demo_mode, reason}` |
| GET | `/api/models` | – | Per model: `name`, `params`, `input_size`, `metrics` (`miou`, `pixel_acc`, `avg_inference_ms`), `runtime_avg_inference_ms` |
| POST | `/api/predict` | multipart: `file`, `model` (`unet` \| `attention_unet` \| `deeplabv3plus`, default `deeplabv3plus`), `plate_diameter_cm` (optional) | A prediction (below) |
| POST | `/api/compare` | multipart: `file`, `plate_diameter_cm` (optional) | `{results: [prediction × 3], total_ms}` |
| GET / DELETE | `/api/history` | – | The last 20 analysis summaries on the server / clear them |

Example prediction:

```jsonc
{
  "model": "deeplabv3plus",
  "inference_ms": 142,
  "width": 1200, "height": 900,
  "mask_png_base64": "…",        // RGBA, one colour per class, transparent background
  "overlay_png_base64": "…",     // mask blended over the photo at 50 %
  "items": [
    {"class_id": 66, "name": "rice", "color": "#f4a261", "category": "grain",
     "pixel_fraction": 0.31, "area_cm2": 112.4, "est_grams": 180,
     "kcal_per_100g": 130, "est_kcal": 234, "confidence": 0.87}
  ],
  "total_kcal": 612,
  "plate_detected": true, "px_per_cm": 30.8, "scale_method": "plate",
  "assumptions": ["Plate detected (hough); its diameter is assumed to be 26 cm, …", "…"],
  "demo_mode": false
}
```

Errors return `{"detail": "…"}`:
- **415**: not a JPEG, PNG or WebP
- **413**: over 10 MB
- **400**: empty or corrupt file, or an unknown model
- **422**: invalid plate diameter or missing file

Class ids follow FoodSeg103's `category_id.txt` (0 = background, 66 = rice, 87 = broccoli, …).

## How calories are estimated

1. **Scale:** OpenCV looks for the plate (Hough circle, then the largest well-fitting
   ellipse). A candidate must be at least half the photo's shorter side, mostly inside the
   frame, and have a rim that follows real edges. Otherwise it is rejected (glasses, bowls and
   random arcs through food). Pixels per cm = plate diameter in pixels ÷ plate diameter (26 cm by default,
   changeable under *Advanced*). If no plate is found, the photo is assumed to span **35 cm**.
2. **Area:** class pixels ÷ (pixels per cm)² = cm².
3. **Weight:** area × typical **thickness** × typical **density** for that food
   ([food_db.json](backend/app/nutrition/food_db.json)). The defaults are per category:

   | Category | Thickness (cm) | Density (g/cm³) |
   | --- | ---: | ---: |
   | Grains (rice, pasta, noodles) | 2.0 | 0.80 |
   | Soups / dal | 4.0 | 1.00 |
   | Sauces / curries | 1.0 | 1.05 |
   | Drinks | 6.0 | 1.00 |
   | Breads / baked | 2.5 | 0.35 |
   | Meat | 1.5 | 1.05 |
   | Fruit | 2.5 | 0.85 |
   | Vegetables | 1.5 | 0.55 |
   | Leafy greens | 1.0 | 0.25 |

   Many classes override these (e.g. broccoli 3 cm × 0.35, popcorn 3 cm × 0.05).
4. **Liquids:** drinks and soups count as **one typical serving** (250 ml; a glass of wine is
   150 ml) instead of area × depth, because glasses and bowls are not photographed top-down.
5. **Caps:** each item is capped at a typical maximum portion for its food type (e.g. rice
   450 g, meat 400 g, fruit 400 g), and a photo's total is capped at **2,000 kcal**
   (`NIBBLE_MAX_TOTAL_KCAL`). When a cap applies, all portions are scaled down and the
   response explains it in `assumptions`.
6. **Calories:** grams × kcal per 100 g ÷ 100, using rounded USDA FoodData Central-style
   averages for a typical cooked or ready-to-eat form.

All 103 FoodSeg103 classes are covered. Common Indian dishes are listed as aliases of the
matching ingredient class (e.g. *rajma → red beans*, *roti/naan → bread*, *dal → soup*,
*bhindi → okra*). **The values are approximate.** The file says so, and every result lists its
assumptions.

### Limitations

- **Limited Indian food coverage.** FoodSeg103 covers mostly Western and East Asian dishes, so
  Indian dishes (curries, dal, roti, biryani…) are often mislabelled. The UI says so under
  every result.
- **Short training.** U-Net and Attention U-Net had 10–15 epochs at 256 px on a free GPU
  (test mIoU 6–11 %). DeepLabV3+ was retrained for 40 epochs at 512 px (29.9 %). All are
  well below published FoodSeg103 results, and photos unlike the dataset (e.g. a packed
  flat-lay of raw produce) still get many wrong labels. Items with confidence below 30 %
  are shown as "uncertain" and left out of the total by default, and any label can be
  corrected in the results table.
- One 2D photo has no depth, so thickness is a per-food guess. Heaped, stacked or hidden food
  is under- or over-counted.
- Oil, ghee, butter, sugar and dressings are largely invisible but calorie-dense.
- FoodSeg103 labels *ingredients*, not dishes, so a curry is counted as "sauce" and a dal as
  "soup".
- Plate sizes vary (thalis are often 30 cm or more). The estimate scales with the square of the
  assumed diameter, so set it under *Advanced* when you know it.
- Strongly angled photos distort areas. Top-down shots work best.
- **Demo mode** guesses foods from colour clusters (k-means in LAB space), so it is
  illustrative only.
- Nibble is not medical or dietary advice.

## Results

Test set: the official FoodSeg103 test split (2,135 images the models never trained on).

| Model | Training | Test mIoU | Pixel accuracy | Params |
| --- | --- | ---: | ---: | ---: |
| U-Net (from scratch) | 15 epochs, 256 px | 6.4 % | 62.5 % | 31.0M |
| Attention U-Net (ResNet34) | 10 epochs, 256 px | 10.6 % | 68.9 % | 24.6M |
| DeepLabV3+ (ResNet34) | 10 epochs, 256 px | 21.0 % | 73.2 % | 22.5M |
| **DeepLabV3+ (ResNet34), retrained** | **40 epochs, 512 px** | **29.9 %** | **76.0 %** | 22.5M |

The first three rows are a like-for-like comparison: same data and a similar budget.
DeepLabV3+ won it, so it was then retrained for longer at a higher resolution. That retrained
model is the one Nibble uses (`NIBBLE_DEEPLAB_INPUT_SIZE=512`). On the Compare page it
therefore has a bigger training budget than the other two.

## Agile documentation

**Jira board:** [NIB on Jira](https://riddhimas24cseu0137.atlassian.net/jira/software/projects/NIB/boards/268)
is the source of truth for the backlog, sprints and burndown. The docs below mirror it.

| Document | Contents |
| --- | --- |
| [Product backlog](docs/agile/product-backlog.md) | 6 epics and 34 work items (NIB keys) with acceptance criteria, points and status |
| [Sprint 1](docs/agile/sprint-1.md) | Backend & calorie engine · 23 Nov · 37 pts |
| [Sprint 2](docs/agile/sprint-2.md) | Web frontend · 23–24 Nov · 25 pts |
| [Sprint 3](docs/agile/sprint-3.md) | Model training (Kaggle/Colab) · 24 Nov · 22 pts |
| [Sprint 4](docs/agile/sprint-4.md) | Fixes, honest results & accounts · 24 Nov · 23 pts |
| [Sprint 5](docs/agile/sprint-5.md) | Quality, docs & demo · 25 Nov · 12 pts |
| [Velocity](docs/agile/velocity.md) | Committed vs completed points per sprint, burnup |
| [Retrospectives](docs/agile/retrospectives.md) | One retrospective per sprint |
| [Definition of Done](docs/agile/definition-of-done.md) | Quality bar for every story |

## Future work

- Macronutrients (protein, carbs, fat) per class
- Volume from monocular depth estimation or a reference object (coin or card) instead of fixed
  thickness
- Let users correct a label or portion before saving
- Dish-level recognition (Food-101 / UECFOOD-256 classifier) on top of ingredient masks
- Test-time augmentation and model ensembling on the Compare page
- PWA install and offline history; optional accounts with cloud sync
- ONNX / TorchScript export for faster CPU inference

## Credits

- Datasets: FoodSeg103, UECFOOD-256, Food-101
- Libraries: PyTorch, segmentation_models_pytorch, FastAPI, OpenCV, React, Vite, Tailwind CSS,
  Recharts
- Course: **CSET 455 Agile Software Development Lab, Bennett University**
