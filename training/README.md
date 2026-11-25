# Training Nibble's models (Kaggle or Colab, free GPU)

`train_nibble.ipynb` trains **one model per run** on FoodSeg103 and produces the files the
backend needs. Run it three times, once per model. You can run them **at the same time**, for
example one on Kaggle and one on Colab.

| `MODEL_KEY` | Model | Epochs | Approx. time on a T4 |
| --- | --- | ---: | ---: |
| `deeplabv3plus` | DeepLabV3+ (ResNet34, ImageNet-pretrained) | 10 | ~25–35 min |
| `attention_unet` | U-Net + attention gates (ResNet34, ImageNet-pretrained) | 10 | ~30–40 min |
| `unet` | Baseline U-Net from scratch | 15 | ~45–60 min |

Add about 5 minutes for the first data download and preparation. These times are estimates:
the notebook prints the real time per epoch and how many minutes are left.

**Settings used** (already filled in, so no need to change them): 256×256 input, batch size 16
(halved automatically if memory runs out), AdamW, lr 3e-4 with warm-up and cosine decay,
Cross-Entropy + Dice loss, mixed precision, flips + scale/rotate + colour jitter.

**Dataset:** Hugging Face [`EduardoPacheco/FoodSeg103`](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103).
It needs no login and is checked to work: 4,983 train images and 2,135 test images (Hugging
Face calls the official test split "validation"). The masks are PNGs with class ids 0–103. The
notebook holds out 10 % of the train split to pick the best epoch and reports final numbers on
the official test split. You don't need to add any dataset on Kaggle. The notebook downloads
it (about 1.3 GB, roughly 1–3 minutes).

> Folder mode (optional): if you attach a Kaggle dataset with the official
> `Images/img_dir/{train,test}` + `Images/ann_dir/{train,test}` layout, `DATA_SOURCE = "auto"`
> uses it instead. Only the Hugging Face path was tested end to end.

---

## Option A: Kaggle

1. **Account.** Sign in at [kaggle.com](https://www.kaggle.com). Go to *Settings → Phone
   verification* and verify your phone. Without this, you can't use the GPU or the internet.
2. **Create the notebook.** Click *Create → New Notebook*, then *File → Import Notebook*, and
   upload `training/train_nibble.ipynb`.
3. **Turn on the GPU.** In the right-hand panel go to *Session options → Accelerator* and
   choose **GPU T4 x2**. Don't pick P100: recent PyTorch no longer supports it, and the
   notebook stops with a message if you do.
4. **Turn on the internet.** In the same panel set *Internet* to **On**. The notebook needs it
   to download the dataset, packages and ImageNet weights.
5. **Quick test first.** In the first code cell, set
   ```python
   MODEL_KEY = "deeplabv3plus"
   QUICK_RUN = True
   ```
   and click **Run All**. It should finish in about 5 minutes with `DONE` at the bottom.
   (Quick runs save `deeplabv3plus_quick.pth`, which is a pipeline check, not a real model.)
6. **Real training.** Set `QUICK_RUN = False`. Then either:
   - click **Run All** and keep the tab open, **or (better)**
   - click **Save Version → Save & Run All (Commit) → Save**. This runs in the background
     (you can close the browser) for up to 12 hours.
7. **Download.** When it finishes, open the version (*View Active Events* / the version page),
   go to the **Output** tab and download `nibble_outputs/nibble_<model>_outputs.zip`. In an
   interactive session, use the *Output* section of the right-hand panel instead.
8. Repeat from step 5 with the next `MODEL_KEY`. Kaggle gives about 30 GPU hours per week, and
   you can run two sessions at once.

## Option B: Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com), then *File → Upload
   notebook*, and pick `training/train_nibble.ipynb`.
2. Go to *Runtime → Change runtime type → T4 GPU → Save*.
3. Set `MODEL_KEY` and `QUICK_RUN = True`, then *Runtime → Run all*. If Colab warns that the
   notebook was not authored by Google, click **Run anyway**.
4. When it says `DONE`, set `QUICK_RUN = False` and run all again.
5. At the end, the zip downloads automatically. If it doesn't, open the 📁 *Files* panel →
   `nibble_outputs/` → right-click the zip → *Download*.
6. Optional: set `COLAB_SAVE_TO_DRIVE = True` to save outputs to Google Drive, so they survive
   a disconnect. You'll be asked to allow Drive access.

Keep the Colab tab open. Free Colab disconnects idle sessions after a while.

## Running models in parallel

Use one platform per model, e.g. Kaggle session 1: `unet` (the longest), Kaggle session 2:
`attention_unet`, Colab: `deeplabv3plus`. Each run is independent and writes its own files.

## If a session dies (resume)

The notebook saves `checkpoints/<model>_last.pth` after **every epoch** and resumes from it
automatically (`RESUME = True`) when you run all cells again **in the same session/machine**:
- **Colab with `COLAB_SAVE_TO_DRIVE = True`:** run all again, even in a new session. It
  resumes from Drive.
- **Kaggle:** a *Save & Run All* commit can't be resumed. Because each model fits well within
  the limit, simply run it again. `TIME_LIMIT_MINUTES = 75` also makes training stop cleanly
  (and still evaluate and save) if it runs long.

## What you get

`nibble_<model>_outputs.zip` contains:

| File | Use |
| --- | --- |
| `<model>.pth` | trained weights (plain `state_dict`) → `backend/weights/` |
| `metrics_<model>.json` | `{"<model>": {"miou", "pixel_acc", "avg_inference_ms"}}` → `backend/weights/` |
| `history_<model>.csv`, `curves_<model>.png` | loss and mIoU per epoch, for your report |
| `samples_<model>.png` | image / ground truth / prediction grid |
| `per_class_iou_<model>.csv` | IoU for each of the 104 classes |
| `report_<model>.json` | all settings plus params, best val mIoU, test mIoU, device |

mIoU is the mean IoU over classes that appear in the test set (background included), and pixel
accuracy covers all pixels. `avg_inference_ms` is the GPU time for one 256×256 image. The
Compare page shows the server's own live timing once you've used it.

## Put the weights into Nibble

1. Unzip each archive and copy `<model>.pth` and `metrics_<model>.json` into
   `backend/weights/`:
   ```
   backend/weights/unet.pth                 backend/weights/metrics_unet.json
   backend/weights/attention_unet.pth       backend/weights/metrics_attention_unet.json
   backend/weights/deeplabv3plus.pth        backend/weights/metrics_deeplabv3plus.json
   ```
   The backend merges the `metrics_*.json` files, so you don't need to edit `metrics.json` by
   hand.
2. Check them before starting the server:
   ```bash
   cd backend
   .venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
   python scripts/verify_weights.py
   ```
   Each model should print `[ OK ]`. If one prints `[FAIL]`, it shows the exact missing,
   unexpected or wrongly shaped keys plus a hint (e.g. `set NIBBLE_NUM_CLASSES=...`).
3. Start the backend. `GET /api/health` should show `"demo_mode": false` for the trained
   models.

### Trained one model at a different size?

If you retrain a single model at another `INPUT_SIZE` (e.g. DeepLabV3+ at 512), set only that
model's size so the others keep 256. Put this in `backend/.env`:

```
NIBBLE_DEEPLAB_INPUT_SIZE=512
```

(`NIBBLE_UNET_INPUT_SIZE` and `NIBBLE_ATTENTION_UNET_INPUT_SIZE` work the same way.)

### Backend settings for these weights

The notebook trains with the **backend defaults**, so no environment variables are needed:

| Env var | Value |
| --- | --- |
| `NIBBLE_INPUT_SIZE` | `256` |
| `NIBBLE_NUM_CLASSES` | `104` |
| `NIBBLE_UNET_BASE_CHANNELS` | `64` |
| `NIBBLE_UNET_BILINEAR` | `false` |
| `NIBBLE_ATTENTION_UNET_ENCODER` | `resnet34` |
| `NIBBLE_DEEPLAB_ENCODER` | `resnet34` |

## Troubleshooting

| Message | Fix |
| --- | --- |
| `No GPU found` | Kaggle: Accelerator → GPU T4 x2. Colab: Runtime → Change runtime type → T4 GPU |
| `The GPU (Tesla P100…) is not usable` | Kaggle: switch the accelerator to GPU T4 x2 |
| `could not download ImageNet weights` | Kaggle: Internet → On (phone verification needed). Training continues without pretraining but will be less accurate |
| Connection errors while preparing the data | Re-run the cell. Hugging Face downloads resume |
| `Out of GPU memory, trying batch size 8` | Nothing to do: it lowered the batch size automatically |
| `Stopping early: TIME_LIMIT_MINUTES` | Results are still evaluated and saved. Raise the limit or run again to continue |

## Changing the model code

The cell that writes `nibble_arch.py` is generated from `backend/app/ml/architectures.py`. If
you change the architectures, regenerate the notebook:

```bash
python training/build_notebook.py
```

`backend/tests/test_training_notebook.py` fails in CI if you forget.
