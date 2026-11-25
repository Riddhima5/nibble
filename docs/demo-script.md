# Nibble: demo script (5 minutes)

For the CSET 455 project demo (Jira NIB-39). Rehearse it once end to end with a timer.

## 30 minutes before

- [ ] **Restart Chrome** and keep only the tabs below open. Nibble needs free RAM; a long
      Chrome session can use 8 GB or more.
- [ ] Double-click **`start.bat`**. Wait for `Nibble is running: http://localhost:5173`.
- [ ] Do one throwaway analysis so the models are warm.
- [ ] **History page → Clear history** (start clean).
- [ ] Open these tabs, in this order:
  1. Nibble Analyze: http://localhost:5173
  2. Nibble Compare: http://localhost:5173/compare
  3. Nibble About: http://localhost:5173/about
  4. Jira board: https://riddhimas24cseu0137.atlassian.net/jira/software/projects/NIB/boards/268
- [ ] Put the demo photos in one folder on the desktop (see *Photos* below).
- [ ] Browser zoom 100–110 %, light mode (projectors wash out dark mode), notifications off.
- [ ] Backup: screenshots of each step in case Wi-Fi, the laptop or a server misbehaves.

## Photos

| # | Photo | Used for | What should happen |
| --- | --- | --- | --- |
| 1 | **Good plate**: a single plate, 3–4 clearly separate foods, shot from above | Analyze walkthrough | Sensible labels, overlay matches the food |
| 2 | **Sausage, mash & peas** (your test photo) | Correcting labels | Meat flagged "check label"; you change it to Sausage, mash to Potato, and mark the pepper grinder "Not food" |
| 3 | Same as photo 1 (or a second good plate) | Compare page | Three overlays; DeepLabV3+ visibly cleanest |
| 4 | **Thali or the fruit/vegetable flat-lay** | Limitations | Shows honestly what the model can't do |

Use photos where the model does well for 1 and 3, chosen from the FoodSeg103 *test* set
(images the model never trained on).

## Script

### 0:00 – 0:30 · The problem
> "Nibble — *know what you eat*. You photograph your plate, and Nibble finds each food
> pixel by pixel, estimates the portion and adds up the calories. Under the hood I trained
> and compared three segmentation models on FoodSeg103, a dataset of 7,000 food photos with
> 103 ingredient classes."

### 0:30 – 1:45 · Analyze (photo 1)
1. Drag photo 1 in. Point out that the default model is **DeepLabV3+** (the "Best mIoU"
   badge) and click **Analyze**.
2. Overlay: move the **opacity slider**, then **hover a legend chip** so that food lights up.
3. **Total kcal**, donut, and the item table (plate share, grams, kcal, confidence).
4. Open **"How we estimated this"**:
   > "The calorie estimate is transparent: it finds the plate to get the scale, area ×
   > typical thickness × density gives grams, then kcal per 100 g. Drinks count as one
   > serving, and every assumption is listed — no black box."

### 1:45 – 2:45 · When the model is wrong (photo 2)
> "Testing on real photos showed the model confuses similar foods. Here it calls the
> sausages chicken and pork — but it marks them **check label** because it was unsure."

1. Open the food dropdown on the first meat row: the model's guesses with percentages, then
   **Other foods → Sausage**. Grams and kcal update.
2. Mash: **Rice → Potato**.
3. Pepper grinder: **Not food**, and it drops out of the total.
   > "Low-confidence items are greyed out and left out of the total by default, and
   > corrections are saved to History."

### 2:45 – 3:30 · Compare models (photo 3)
1. **Compare** tab → upload → **Compare all three**.
2. Scroll to the metrics table:

   | Model | Training | mIoU | Pixel accuracy |
   | --- | --- | ---: | ---: |
   | U-Net (from scratch) | 15 ep, 256 px | 6.4 % | 62.5 % |
   | Attention U-Net (ResNet34) | 10 ep, 256 px | 10.6 % | 68.9 % |
   | DeepLabV3+ (ResNet34) | 10 ep, 256 px | 21.0 % | 73.2 % |
   | **DeepLabV3+, retrained** | **40 ep, 512 px** | **29.9 %** | **76.0 %** |

   > "First a fair comparison with the same data and budget: the pretrained encoder roughly
   > doubles mIoU, and DeepLabV3+'s multi-scale context doubles it again — while being the
   > smallest model. So we put our remaining GPU time into the winner: 40 epochs at 512
   > pixels took it from 21 to 30 percent mIoU. That retrained model is what the app uses —
   > which is also why it has the bigger training budget on this page."

### 3:30 – 4:15 · How we worked (Jira)
Switch to the Jira board.
> "Five sprints. Sprint 1 the backend and calorie engine, Sprint 2 the web app, Sprint 3
> training on free Kaggle and Colab GPUs. In Sprint 4 testing exposed real problems — a
> drink photo estimated at over 5,000 kcal, and wrong labels — so we logged them as bugs and
> fixed them: serving sizes and caps, warm-up timing, and the honest-results UI. That's the
> inspect-and-adapt loop. 84 of 119 points are done; average velocity 28 points per sprint."

### 4:15 – 4:50 · Limitations (photo 4)
Analyze the thali or flat-lay, then show **About → Limitations**.
> "This is where it struggles: FoodSeg103 has very few Indian dishes, and the models had
> short training — 10 to 15 epochs at 256 pixels. Next steps are longer training at higher
> resolution, which is already set up, and fine-tuning on Indian food data."

### 4:50 – 5:00 · Close
> "Nibble: an end-to-end food recognition app, three models compared, honest about its
> uncertainty, built in five sprints. Thank you."

## Likely questions

| Question | Answer |
| --- | --- |
| Why is mIoU only 30 %? | 103 classes, many of them rare, and a free GPU: 40 epochs at 512 px in about 3.5 hours. Published FoodSeg103 models train far longer with larger backbones. Going from 256 px / 10 epochs to 512 px / 40 epochs already raised it from 21 % to 30 %. |
| Isn't the comparison unfair now? | The fair comparison is the first three rows (same budget), and DeepLabV3+ won it. Only the winner was retrained, because GPU time was limited. |
| Why three models? | To compare a from-scratch baseline, the effect of a pretrained encoder with attention gates, and multi-scale context (ASPP). |
| How accurate are the calories? | Rough. Area comes from a single 2D photo; thickness and density are per-food typical values; oil and sauces are invisible. Every assumption is shown in the app. |
| What if there's no plate? | It assumes the photo is about 35 cm wide and says so. Implausible portions are capped per food and at 2,000 kcal per photo. |
| How do you know the weights match the code? | The training notebook embeds the backend's model code verbatim, a test fails if they drift, and `verify_weights.py` checks every checkpoint before the server starts. |
| What's tested? | Backend pytest (84 tests) and frontend Vitest (46 tests), run in GitHub Actions without a GPU. |
| How was Agile applied? | Product backlog in Jira with points and acceptance criteria, five sprints with goals, a Definition of Done, velocity tracking, and bugs found in testing pulled into the next sprint. |

## If something goes wrong

| Problem | Fix |
| --- | --- |
| "Can't reach the Nibble server" | The `start.bat` window was closed. Run it again (about 10 s). |
| "Port already in use" | An old Nibble is still running. Close its window, or end Python/Node in Task Manager. |
| Analyze hangs or the PC is slow | Chrome is eating memory. Close tabs, or switch to the backup screenshots. |
| A photo gives a silly result | Say so ("this is a known limitation") and move to the next photo. |
