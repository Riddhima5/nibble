# Nibble: Product Backlog

**Product:** Nibble, "Know what you eat". A web app that segments food in a photo and estimates
its calories, and compares three segmentation models.
**Product owner / team:** solo project (CSET 455 Agile Software Development Lab, Bennett University)
**Estimation:** story points on the Fibonacci scale (1, 2, 3, 5, 8, 13).
**Prioritisation:** MoSCoW (Must / Should / Could / Won't this release).

## Personas

- **Health-conscious student:** photographs meals on a phone and wants a quick calorie estimate.
- **ML reviewer (faculty / evaluator):** wants to see the three architectures compared on the
  same images, with honest metrics.
- **Developer (me):** needs the app to run, be tested and be deployable with one command, even
  without trained weights.

## Summary

| ID    | Story                                   | Epic            | Points | MoSCoW | Sprint |
| ----- | --------------------------------------- | --------------- | -----: | ------ | :----: |
| NB-01 | Segmentation inference API              | ML core         |      8 | Must   |   1    |
| NB-02 | Load models once, any checkpoint format | ML core         |      5 | Must   |   1    |
| NB-03 | Calorie estimation from the mask        | Nutrition       |      8 | Must   |   1    |
| NB-04 | Nutrition table for all 103 classes     | Nutrition       |      5 | Must   |   1    |
| NB-05 | Upload validation and clear errors      | API             |      3 | Must   |   1    |
| NB-06 | Health and model-info endpoints         | API             |      1 | Must   |   1    |
| NB-07 | Upload a photo (drag and drop / picker) | Analyze         |      3 | Must   |   2    |
| NB-08 | Mobile camera capture                   | Analyze         |      2 | Should |   2    |
| NB-09 | Choose model and plate size             | Analyze         |      2 | Should |   2    |
| NB-10 | Segmentation overlay with highlighting  | Results         |      8 | Must   |   2    |
| NB-11 | Calorie total, table and donut chart    | Results         |      5 | Must   |   2    |
| NB-12 | "How we estimated this" assumptions     | Results         |      2 | Must   |   2    |
| NB-13 | Demo mode without trained weights       | ML core         |      5 | Must   |   2    |
| NB-14 | Compare all three models                | Compare         |      5 | Should |   3    |
| NB-15 | Model metrics table and chart           | Compare         |      3 | Should |   3    |
| NB-16 | History of recent analyses              | History         |      3 | Should |   3    |
| NB-17 | About page                              | Content         |      2 | Should |   3    |
| NB-18 | Light/dark mode, responsive, accessible | UX              |      3 | Should |   3    |
| NB-19 | Continuous integration                  | DevOps          |      3 | Must   |   3    |
| NB-20 | One-command Docker setup                | DevOps          |      3 | Should |   3    |
| NB-21 | Project documentation                   | Docs            |      3 | Must   |   3    |
| NB-22 | Macronutrient breakdown                 | Nutrition       |      8 | Won't  |   –    |
| NB-23 | Depth-based volume estimation           | ML core         |     13 | Won't  |   –    |
| NB-24 | Correct a wrong label / portion         | Results         |      5 | Could  |   –    |
| NB-25 | Accounts and cloud-synced history       | History         |      8 | Won't  |   –    |

**Committed for this release:** NB-01 to NB-21 = **82 points**.

---

## Stories and acceptance criteria

### NB-01 Segmentation inference API (8, Must)

*As a health-conscious student, I want the app to find each food in my photo pixel by pixel,
so that it knows what is on my plate and how much of it there is.*

- [ ] `POST /api/predict` accepts an image and a model key (`unet`, `attention_unet`,
      `deeplabv3plus`).
- [ ] The image is resized to the training size (default 512 × 512, configurable), normalised
      with ImageNet statistics and run under `torch.inference_mode()`.
- [ ] Logits are upsampled to the original resolution before `argmax`.
- [ ] Classes covering < 0.5 % of pixels are dropped as noise.
- [ ] Each item reports confidence = mean softmax probability over its pixels.
- [ ] The response includes a colour-coded mask PNG and an overlay PNG at the input size, plus
      `inference_ms`.
- [ ] Uses the GPU if one is available, otherwise the CPU.

### NB-02 Load models once, any checkpoint format (5, Must)

*As the developer, I want the three models loaded once at startup from whatever checkpoint
format I saved, so that requests are fast and I don't have to re-save my weights.*

- [ ] Models are loaded in the app lifespan, not per request.
- [ ] Accepts a raw `state_dict`, a dict with `model_state_dict` (or `state_dict` / `model`),
      and a pickled `nn.Module`.
- [ ] Strips `module.` (DataParallel) and `_orig_mod.` (torch.compile) prefixes.
- [ ] A checkpoint that doesn't fit the architecture is reported with example missing and
      unexpected keys, and does not crash the server.

### NB-03 Calorie estimation from the mask (8, Must)

*As a health-conscious student, I want an estimated weight and calorie count for each food, so
that I can understand roughly how much I'm eating.*

- [ ] The plate is detected with OpenCV (Hough circle, then ellipse fallback).
      Pixels-per-cm = plate pixel diameter ÷ plate diameter (default 26 cm).
- [ ] With no plate, the image width is assumed to span 35 cm, and this is stated in
      `assumptions`.
- [ ] area (cm²) = pixels ÷ (px/cm)²; grams = area × thickness × density;
      kcal = grams × kcal per 100 g ÷ 100.
- [ ] Unit test: a known area gives known grams and kcal (100 cm² of rice → 160 g → 208 kcal).
- [ ] Every assumption is returned in the response.

### NB-04 Nutrition table for all 103 classes (5, Must)

*As an ML reviewer, I want every FoodSeg103 class to have a name, colour and nutrition values,
so that any prediction can be turned into calories.*

- [ ] `food_db.json` covers class ids 0–103 with name, category, kcal/100 g, thickness,
      density and a unique colour.
- [ ] Per-category defaults (grains, curries/liquids, breads, fruit, meat, vegetables, …).
- [ ] Indian equivalents are listed as aliases where a matching class exists (rajma, roti,
      dal, bhindi…).
- [ ] The file is clearly marked as approximate.

### NB-05 Upload validation and clear errors (3, Must)

*As a user, I want a clear message when my file can't be used, so that I know what to do
next.*

- [ ] JPEG, PNG and WebP only (checked by MIME type and by decoding the bytes) → otherwise 415.
- [ ] Files over 10 MB → 413. An empty or corrupt file → 400. An unknown model → 400.
      An invalid plate size → 422.
- [ ] Phone EXIF rotation is respected. Very large photos are downscaled and the response says
      so.

### NB-06 Health and model-info endpoints (1, Must)

*As the developer, I want to see which models are loaded and why any are in demo mode, so that
I can debug my weights quickly.*

- [ ] `GET /api/health` returns status, device and per-model `demo_mode` with a reason.
- [ ] `GET /api/models` returns name, parameter count, input size and metrics from
      `weights/metrics.json`.

### NB-07 Upload a photo (3, Must)

*As a health-conscious student, I want to drag a photo in or pick one, so that I can analyse
any picture I already have.*

- [ ] Drag and drop and click-to-upload both work, with an image preview.
- [ ] The wrong type or size is rejected in the browser with friendly text before any upload.
- [ ] All controls are keyboard reachable and labelled.

### NB-08 Mobile camera capture (2, Should)

*As a student at the canteen, I want to take the photo straight from my phone camera, so that
logging a meal takes seconds.*

- [ ] A "Take a photo" button uses `<input capture="environment">`.
- [ ] The layout works at 360 px width, with a thumb-friendly bottom navigation bar.

### NB-09 Choose model and plate size (2, Should)

*As an ML reviewer, I want to pick which model runs and set the real plate size, so that I can
test each architecture and improve the scale.*

- [ ] Three model options, with DeepLabV3+ as the default.
- [ ] An optional plate diameter (10–60 cm) under "Advanced".

### NB-10 Segmentation overlay with highlighting (8, Must)

*As a user, I want to see what the model found on top of my photo, so that I can trust (or
question) the result.*

- [ ] Original and overlay are shown side by side (stacked on mobile).
- [ ] An opacity slider changes the mask strength live.
- [ ] Hovering or focusing a legend item, table row or donut slice highlights that class and
      dims the rest (canvas rendering).

### NB-11 Calorie total, table and donut chart (5, Must)

*As a health-conscious student, I want a clear total and a per-item breakdown, so that I can see
which food contributes most.*

- [ ] A big total-kcal card.
- [ ] A table with area, grams, kcal and confidence per item.
- [ ] A donut chart of the calorie share, in the same colours as the mask, with a tooltip.
- [ ] When no food is detected: "Hmm, no food spotted on this plate".

### NB-12 "How we estimated this" (2, Must)

*As an ML reviewer, I want every assumption visible, so that the estimate is transparent.*

- [ ] An expandable section lists the response's `assumptions` and the formula.

### NB-13 Demo mode without trained weights (5, Must)

*As the developer, I want the app to work end to end before my training finishes, so that I
can build and demo the UI.*

- [ ] A missing or bad checkpoint → that model uses the colour-clustering demo segmenter
      (k-means in LAB, plate/background removal).
- [ ] The API returns `demo_mode: true`, and the UI shows "Demo mode — trained weights not
      loaded".
- [ ] The server never crashes because weights are absent. CI runs with no weights at all.

### NB-14 Compare all three models (5, Should)

*As an ML reviewer, I want to run one photo through all three models, so that I can compare
their masks, totals and speed.*

- [ ] `POST /api/compare` returns three results with inference times, using one shared plate
      scale.
- [ ] Three overlay cards in a row (stacked on mobile), each with total kcal, ms and items.

### NB-15 Model metrics table and chart (3, Should)

*As an ML reviewer, I want mIoU, pixel accuracy, size and speed side by side, so that I can
judge the trade-offs.*

- [ ] A table with mIoU, pixel accuracy, parameters, input size and average inference ms.
- [ ] A bar chart for accuracy (when metrics exist) and for inference time.
- [ ] Missing metrics show "—" plus a hint to add `metrics.json`.

### NB-16 History of recent analyses (3, Should)

*As a health-conscious student, I want my last analyses saved, so that I can look back at what
I ate.*

- [ ] The last 20 analyses are stored in `localStorage` (thumbnail, date, model, total kcal).
- [ ] Clicking an entry reopens the full result. Single delete, and clear-all with
      confirmation.
- [ ] Survives a full storage quota by dropping the oldest entries.

### NB-17 About page (2, Should)

*As an evaluator, I want a page explaining the models, datasets and method, so that I can
understand the project without reading the code.*

- [ ] Architectures with a simple diagram each, the datasets, the calorie method, limitations
      and the course credit.

### NB-18 Light/dark mode, responsive, accessible (3, Should)

*As any user, I want the app to be comfortable to use on my device and theme, so that it's
pleasant and inclusive.*

- [ ] A light/dark toggle that remembers the choice and follows the OS by default.
- [ ] Labelled inputs, a skip link, visible focus, alt text, and AA-contrast buttons.

### NB-19 Continuous integration (3, Must)

*As the developer, I want lint and tests to run on every push, so that regressions are caught
early.*

- [ ] A GitHub Actions workflow runs ruff, black, pytest (with coverage ≥ 70 % on `nutrition/`
      and `api/`), ESLint, Prettier, tsc, Vitest and the build.
- [ ] Passes without model weights or a GPU.

### NB-20 One-command Docker setup (3, Should)

*As an evaluator, I want to start the whole app with one command, so that I can try it without
setting up Python and Node.*

- [ ] `docker compose up --build` serves the frontend on :8080 and the API on :8000.
- [ ] The weights folder is mounted read-only. The app still runs locally without Docker.

### NB-21 Project documentation (3, Must)

*As an evaluator, I want clear docs, so that I can set up, use and assess the project.*

- [ ] README (setup, weights, env vars, API, method, limitations), an architecture doc with
      diagrams, and these Agile artifacts.

### Not in this release

- **NB-22 Macronutrients (Won't):** needs per-class protein/fat/carb data and validation.
- **NB-23 Depth-based volume (Won't):** needs a depth model or a reference object; research
  scope.
- **NB-24 Correct a label or portion (Could):** let users fix a class or slide grams before
  saving.
- **NB-25 Accounts and cloud history (Won't):** privacy and hosting work beyond a lab project.
