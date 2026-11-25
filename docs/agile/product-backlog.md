# Nibble: Product Backlog

This mirrors the Jira project **NIB**:
[board](https://riddhimas24cseu0137.atlassian.net/jira/software/projects/NIB/boards/268) ·
[all issues](https://riddhimas24cseu0137.atlassian.net/issues?jql=project%20%3D%20NIB%20ORDER%20BY%20key%20ASC).
Jira is the source of truth. Statuses below are as of **24 Nov 2026**.

**Estimation:** story points (Fibonacci). **Prioritisation:** Jira priority
(Highest → Low). All times are IST (UTC+5:30).

## Epics

| Key | Epic |
| --- | --- |
| NIB-1 | Backend & ML inference pipeline |
| NIB-2 | Calorie estimation |
| NIB-3 | Web frontend |
| NIB-4 | Model training & evaluation |
| NIB-5 | Accounts & result quality |
| NIB-6 | Quality, docs & delivery |

## Backlog

| Key | Type | Summary | Epic | Pts | Priority | Sprint | Status |
| --- | --- | --- | --- | ---: | --- | :---: | --- |
| NIB-7 | Story | Set up repository structure and tooling | NIB-6 | 2 | High | S1 | Done |
| NIB-8 | Story | FastAPI app with health and models endpoints | NIB-1 | 3 | High | S1 | Done |
| NIB-9 | Story | Model registry loads all three architectures at startup | NIB-1 | 5 | High | S1 | Done |
| NIB-10 | Story | Predict endpoint returns mask, overlay and detected items | NIB-1 | 8 | Highest | S1 | Done |
| NIB-11 | Story | Compare endpoint runs one image through all three models | NIB-1 | 3 | Medium | S1 | Done |
| NIB-12 | Story | Demo mode when trained weights are missing | NIB-1 | 5 | High | S1 | Done |
| NIB-13 | Story | Nutrition database for all FoodSeg103 classes | NIB-2 | 3 | High | S1 | Done |
| NIB-14 | Story | Plate detection for pixel-to-cm scale | NIB-2 | 5 | Medium | S1 | Done |
| NIB-15 | Story | Gram and calorie calculation with listed assumptions | NIB-2 | 3 | High | S1 | Done |
| NIB-16 | Story | App shell, routing, Nibble branding and dark mode | NIB-3 | 3 | High | S2 | Done |
| NIB-17 | Story | Image upload with drag-and-drop and mobile camera | NIB-3 | 3 | Highest | S2 | Done |
| NIB-18 | Story | Segmentation overlay with opacity slider and legend | NIB-3 | 5 | High | S2 | Done |
| NIB-19 | Story | Results table, total kcal card and calorie donut chart | NIB-3 | 5 | High | S2 | Done |
| NIB-20 | Story | Compare page with three overlays and metrics table | NIB-3 | 5 | Medium | S2 | Done |
| NIB-21 | Story | History page for recent analyses | NIB-3 | 2 | Low | S2 | Done |
| NIB-22 | Story | About page: models, datasets, method, limitations | NIB-3 | 2 | Low | S2 | Done |
| NIB-23 | Story | Training notebook for Kaggle and Colab | NIB-4 | 8 | Highest | S3 | Done |
| NIB-24 | Research Item | Verify FoodSeg103 source, splits and class IDs | NIB-4 | 1 | High | S3 | Done |
| NIB-25 | Task | Quick-run pipeline test on Kaggle GPU | NIB-4 | 1 | High | S3 | Done |
| NIB-26 | Task | Train baseline U-Net (Kaggle) | NIB-4 | 3 | High | S3 | Done |
| NIB-27 | Task | Train Attention U-Net with ResNet34 encoder (Colab) | NIB-4 | 3 | High | S3 | Done |
| NIB-28 | Task | Train DeepLabV3+ with ResNet34 encoder (Colab) | NIB-4 | 3 | High | S3 | Done |
| NIB-29 | Story | Weight verification script and automatic metrics merge | NIB-4 | 3 | High | S3 | Done |
| NIB-30 | Bug | Calorie totals far too high for drinks and close-ups | NIB-2 | 5 | Highest | S4 | In Progress |
| NIB-31 | Bug | Average inference time inflated by cold first request | NIB-1 | 2 | Medium | S4 | In Progress |
| NIB-32 | Story | Honest results UI: plate share, uncertain items, coverage note | NIB-5 | 3 | High | S4 | To Do |
| NIB-33 | Story | Sign up, log in and log out | NIB-5 | 8 | Medium | S4 | To Do |
| NIB-34 | Story | Save analysis history to the user's account | NIB-5 | 5 | Medium | S4 | To Do |
| NIB-35 | Story | Automated tests and CI pipeline | NIB-6 | 3 | High | S5 | To Do |
| NIB-36 | Task | Docker Compose build and push to GitHub | NIB-6 | 2 | Medium | S5 | To Do |
| NIB-37 | Task | Agile documentation: burndown, velocity, retrospectives | NIB-6 | 3 | High | S5 | To Do |
| NIB-38 | Task | README, screenshots and results write-up | NIB-6 | 2 | Medium | S5 | To Do |
| NIB-39 | Task | Demo preparation and rehearsal | NIB-6 | 2 | High | S5 | To Do |
| _new_¹ | Story | "Try a demo" with sample photos from the FoodSeg103 test set | NIB-3 | 3 | High | S5 | In Progress |
| NIB-40 | Story | Fine-tune on an Indian food segmentation dataset (future) | NIB-4 | 13 | Low | – | To Do |

**Planned across sprints:** 119 points (S1 37 · S2 25 · S3 22 · S4 23 · S5 12).
**Not in a sprint:** NIB-40 (13 points). It is a product backlog item for a later release.

¹ Added during Sprint 5 (25 Nov 2026) and not yet on the Jira board. Create it in Jira under
epic NIB-3 and replace "_new_" with its key. It adds 3 points to Sprint 5 (12 → 15).

---

## Stories and acceptance criteria

Copied from the Jira issue descriptions.

### Backend & ML inference pipeline (NIB-1)

**NIB-8 FastAPI app with health and models endpoints** (3)
*As a frontend developer I want /api/health and /api/models endpoints so that the UI knows
which models are loaded and their metrics.*
- GET /api/health returns status and per-model loaded/demo state
- GET /api/models returns name, params, input size, mIoU, pixel accuracy
- CORS configured for the frontend origin

**NIB-9 Model registry loads all three architectures at startup** (5)
*As a user I want models loaded once at startup so that each prediction is fast.*
- U-Net, Attention U-Net and DeepLabV3+ built from architectures.py
- Accepts plain state_dict or checkpoint dict; strips `module.` prefix
- Uses GPU if available, else CPU

**NIB-10 Predict endpoint returns mask, overlay and detected items** (8)
*As a user I want to upload a food photo and get a segmentation result so that I can see what
is on my plate.*
- POST /api/predict accepts JPEG/PNG/WebP up to 10 MB, rejects others with a clear 4xx
- Returns colour mask, overlay, detected items with confidence, inference time
- Classes under 0.5% of pixels are dropped as noise

**NIB-11 Compare endpoint runs one image through all three models** (3)
*As a student evaluating models I want one image run through all three models so that I can
compare them side by side.*
- POST /api/compare returns three results with inference time each
- Works when some models are in demo mode

**NIB-12 Demo mode when trained weights are missing** (5)
*As a developer I want the app to run without trained weights so that the UI can be built and
demoed before training finishes.*
- Missing checkpoint → model runs in demo mode, never crashes
- API returns demo_mode: true; UI shows a banner
- /api/health explains why a model is in demo mode

**NIB-31 Average inference time inflated by cold first request** (Bug, 2)
Found: the first request after startup is slow (U-Net ~2.9 s vs ~0.34 s warm), and it is
included in the Compare page average.
Fix: a warm-up inference pass for all three models at startup; exclude the first request from
the average.

### Calorie estimation (NIB-2)

**NIB-13 Nutrition database for all FoodSeg103 classes** (3)
*As a user I want calorie values per food so that estimates can be computed.*
- food_db.json covers all 103 classes + background
- Each entry has kcal/100 g, density and thickness defaults
- File clearly marked as approximate

**NIB-14 Plate detection for pixel-to-cm scale** (5)
*As a user I want portion sizes scaled to my plate so that gram estimates are realistic.*
- OpenCV detects the plate circle and computes pixels per cm from the plate diameter
  (default 26 cm)
- Falls back to a default scale when no plate is found, and says so in assumptions

**NIB-15 Gram and calorie calculation with listed assumptions** (3)
*As a user I want an estimated weight and kcal per item and a total so that I know what I'm
eating.*
- grams = area × thickness × density; kcal = grams × kcal/100 g
- Response lists every assumption used
- Unit tests check known area → known grams/kcal

**NIB-30 Calorie totals far too high for drinks and close-ups** (Bug, 5)
Found: a drink photo returned 5,143 kcal. The plate detector picked up the glass rim as a
26 cm plate, and liquids get a fixed 6 cm depth over their whole visible area.
Fix:
- Fixed serving size for drinks (e.g. 250 ml)
- Per-item and per-image caps, noted in assumptions when applied
- Reject circles too small to be a plate

Done when the drink photo and 2–3 normal plates give plausible totals.

### Web frontend (NIB-3)

**NIB-16 App shell, routing, Nibble branding and dark mode** (3)
*As a user I want a clean, branded app so that it feels like a real product.*
- React Router with Analyze, Compare, History, About
- Nibble logo (plate with a bite), favicon, title "Nibble — Know what you eat"
- Light/dark mode toggle; responsive mobile-first layout

**NIB-17 Image upload with drag-and-drop and mobile camera** (3)
*As a user I want to drag, pick or photograph my plate so that analysing food is quick.*
- Drag-and-drop, click to upload, camera capture on mobile
- Image preview; model selector (DeepLabV3+ default); optional plate diameter
- Friendly errors for wrong file type or server down

**NIB-18 Segmentation overlay with opacity slider and legend** (5)
*As a user I want to see which part of the plate is which food so that I can trust the
result.*
- Original and overlay side by side
- Opacity slider; legend chips per detected food
- Hovering a legend item highlights that class on the canvas

**NIB-19 Results table, total kcal card and calorie donut chart** (5)
*As a user I want a clear calorie summary so that I can see the total and what contributes
most.*
- Total kcal card; donut chart of kcal per item
- Item-by-item table with grams, kcal, confidence
- Expandable "How we estimated this" section

**NIB-20 Compare page with three overlays and metrics table** (5)
*As a student I want to compare the three models visually and by metrics so that I can
present the evaluation.*
- Three overlays in a row with total kcal and inference time
- Metrics table/bar chart: mIoU, pixel accuracy, params, avg inference ms

**NIB-21 History page for recent analyses** (2)
*As a user I want to see my last analyses so that I can revisit them.*
- Last 20 analyses stored locally with thumbnail, date, model, total kcal
- Click to reopen; clear button

**_new_¹ "Try a demo" with sample photos from the FoodSeg103 test set** (3, Sprint 5)
*As a presenter (or a first-time visitor without a food photo to hand) I want to try Nibble on
good sample photos in one click so that I can see what it does without hunting for an image.*
- The 4 sample photos come from the FoodSeg103 **test** split (never seen in training), picked
  by `backend/scripts/pick_demo_images.py`, which scores each image by per-image mIoU of the
  best model against its ground truth and prefers clear photos with 2–5 foods
- "Try a demo" next to the upload area shows the 4 photos as labelled thumbnails; normal
  upload is unchanged
- Clicking a thumbnail runs it **live** through the normal /api/predict call with the selected
  model (no cached or precomputed results)
- The result shows the badge "Sample photo from the FoodSeg103 test set"
- The same thumbnails on the Compare page compare all three models in one click
- The sample images are preloaded in the browser; the models are warmed up at startup
- Vitest covers the button, the thumbnails, live calls and the badge

**NIB-22 About page: models, datasets, method, limitations** (2)
*As a reviewer I want an explanation of how Nibble works so that I can understand its method
and limits.*
- Short description of each architecture and the datasets
- Calorie method and limitations
- Credit: CSET 455 Agile Software Development Lab, Bennett University

### Model training & evaluation (NIB-4)

**NIB-23 Training notebook for Kaggle and Colab** (8)
*As a developer I want one notebook that trains any of the three models on a free GPU so that
weights load into the backend without mismatches.*
- Uses the exact model code from architectures.py (test fails if they drift)
- 256×256 input, AMP, Dice + CE loss, AdamW + cosine; 10 epochs (pretrained) / 15 (baseline)
- Saves best checkpoint by val mIoU, metrics JSON, curves, sample predictions, per-class IoU
- QUICK_RUN flag for a 1-epoch pipeline test

**NIB-24 Verify FoodSeg103 source, splits and class IDs** (Research, 1)
Confirm the Hugging Face copy (EduardoPacheco/FoodSeg103) is public, check split sizes
(4,983 train / 2,135 test) and that mask labels are class IDs 0–103.
Outcome: confirmed; no login needed.

**NIB-25 Quick-run pipeline test on Kaggle GPU** (Task, 1)
Run the notebook with QUICK_RUN = True on a Kaggle T4 to confirm data loading, training,
evaluation and saving work on GPU before full runs. Done when the run completes and saves
outputs.

**NIB-26 Train baseline U-Net (Kaggle)** (Task, 3)
Full run of the from-scratch U-Net on a Kaggle T4 (15 epochs, 256px). Done when unet.pth and
metrics_unet.json are in backend/weights/.

**NIB-27 Train Attention U-Net with ResNet34 encoder (Colab)** (Task, 3)
Full run of the pretrained-encoder U-Net with attention gates on a Colab T4 (10 epochs,
256px). Done when attention_unet.pth and metrics_attention_unet.json are in backend/weights/.

**NIB-28 Train DeepLabV3+ with ResNet34 encoder (Colab)** (Task, 3)
Full run of DeepLabV3+ on a Colab T4 (10 epochs, 256px). Moved from the Kaggle queue to
Colab because Kaggle ran one GPU job at a time. Done when deeplabv3plus.pth and
metrics_deeplabv3plus.json are in backend/weights/.

**NIB-29 Weight verification script and automatic metrics merge** (3)
*As a developer I want to check trained weights before starting the server so that
mismatches are caught early.*
- verify_weights.py prints OK or the exact shape mismatch with a settings hint
- Backend merges metrics_\<model\>.json files; quick-run metrics ignored
- /api/health shows all three models loaded (not demo)

**NIB-40 Fine-tune on an Indian food segmentation dataset (future)** (13, not in a sprint)
*As a user in India I want dishes like dal, raita, roti and sabzi recognised so that
estimates work on everyday meals.*
- Find or annotate an Indian food segmentation dataset
- Fine-tune the best model with longer training (25+ epochs, 384px)
- Measurable improvement on an Indian test set

### Accounts & result quality (NIB-5)

**NIB-32 Honest results UI: plate share, uncertain items, coverage note** (3)
*As a user I want results that show how sure the model is so that I'm not misled by wrong
labels.*
Context: testing on an Indian thali showed misclassifications (raita → ice cream,
dal → sauce) because FoodSeg103 has few Indian dishes, and the Area (cm²) column was
confusing.
- Area column replaced by "Plate share" (%)
- Items under 30% confidence greyed out, tagged "uncertain", excluded from the total by
  default (toggle to include)
- Note about FoodSeg103's limited Indian food coverage
- Default model = highest test mIoU

**NIB-33 Sign up, log in and log out** (8)
*As a user I want an account so that my analyses are saved.*
- POST /api/auth/signup, /api/auth/login (JWT, 7-day expiry), GET /api/auth/me
- Passwords hashed with bcrypt; SQLite database created on startup
- /login and /signup pages in Nibble style with validation and friendly errors
- "Continue as guest"; analysing works without login
- Navbar shows name + Log out when logged in

**NIB-34 Save analysis history to the user's account** (5)
*As a logged-in user I want my history saved to my account so that I can see it on any
device.*
- Analyses saved with date, model, total kcal, items, thumbnail
- GET /api/history and DELETE /api/history/{id}
- Guests keep local history with a "Log in to save your history" banner

### Quality, docs & delivery (NIB-6)

**NIB-7 Set up repository structure and tooling** (2)
*As a developer I want a clean repo with backend, frontend and docs folders so that work can
proceed in parallel.*
- backend/, frontend/, docs/, training/ folders exist
- ruff/black and ESLint/Prettier configured
- .gitignore excludes weights, venv, node_modules

**NIB-35 Automated tests and CI pipeline** (3)
*As a developer I want tests running on every push so that changes don't break the app.*
- pytest: upload validation, health, predict (demo mode), calorie maths, checkpoint loading,
  auth
- Vitest: upload, results table, compare page
- GitHub Actions runs lint + tests without weights or GPU; green on main

**NIB-36 Docker Compose build and push to GitHub** (Task, 2)
Run `docker compose up --build` once to confirm backend + frontend start together, then push
the repo to GitHub so CI runs. Done when compose starts both services and the CI run is green.

**NIB-37 Agile documentation: burndown, velocity, retrospectives** (Task, 3)
Update docs/agile/ to match this Jira board: real sprint dates, actual burndown, velocity per
sprint and a retrospective for each of the 5 sprints. Done when the docs match the Jira
sprints and every retro section is filled in.

**NIB-38 README, screenshots and results write-up** (Task, 2)
Add screenshots to docs/screenshots/, the mIoU / pixel accuracy table for the three models,
training curves, and the limitations (Indian food coverage, short training) to the README.

**NIB-39 Demo preparation and rehearsal** (Task, 2)
Pick 3 test photos the model handles well, plus the thali as a known limitation. Create a demo
account and rehearse a 5-minute walkthrough: Analyze → Compare → Jira board → limitations.
