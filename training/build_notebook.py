"""Generate training/train_nibble.ipynb.

The notebook embeds backend/app/ml/architectures.py *verbatim* and the class names/colours from
backend/app/nutrition/food_db.json, so trained weights load into the backend with no key
mismatches. Re-run this script whenever architectures.py changes:

    python training/build_notebook.py

backend/tests/test_training_notebook.py fails if the notebook is out of date.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "backend" / "app" / "ml" / "architectures.py"
FOOD_DB = ROOT / "backend" / "app" / "nutrition" / "food_db.json"
OUT = ROOT / "training" / "train_nibble.ipynb"

ARCH_MARKER = "%%writefile nibble_arch.py\n"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


def build() -> dict:
    arch_source = ARCH.read_text(encoding="utf-8")
    db = json.loads(FOOD_DB.read_text(encoding="utf-8"))
    names = [c["name"] for c in sorted(db["classes"], key=lambda c: c["id"])]
    colors = [c["color"] for c in sorted(db["classes"], key=lambda c: c["id"])]

    cells = [
        md("""
# 🍪 Nibble: train a FoodSeg103 segmentation model

This notebook trains **one** of Nibble's three models on **FoodSeg103** (103 foods + background)
and produces the files the Nibble backend expects:

| Output | Goes to |
| --- | --- |
| `<model>.pth` (best checkpoint, plain `state_dict`) | `backend/weights/` |
| `metrics_<model>.json` (mIoU, pixel accuracy, inference ms) | `backend/weights/` |
| `history_<model>.csv`, `curves_<model>.png`, `samples_<model>.png`, `per_class_iou_<model>.csv` | your report |

Everything is also zipped into **`nibble_<model>_outputs.zip`**.

**How to use**

1. Set `MODEL_KEY` and `QUICK_RUN` in the next cell.
2. First run with `QUICK_RUN = True` (about 5 minutes) to check that everything works.
3. Then set `QUICK_RUN = False` and run all cells again for the real training (under ~1 hour
   on a T4).

It works on **Kaggle** and **Google Colab** without changes. See `training/README.md` for
step-by-step instructions.
"""),
        code("""
# ===================== EDIT THESE TWO LINES =====================
MODEL_KEY = "deeplabv3plus"  # "unet" | "attention_unet" | "deeplabv3plus"
QUICK_RUN = True             # True = 1 epoch on 200 images (pipeline test). False = full training.
# ================================================================

# Training settings. Leave these alone unless you know you need to change them.
INPUT_SIZE = 256             # must equal the backend's NIBBLE_INPUT_SIZE (its default is 256)
NUM_CLASSES = 104            # FoodSeg103: 103 foods + background (= NIBBLE_NUM_CLASSES)
ENCODER = "resnet34"         # = NIBBLE_ATTENTION_UNET_ENCODER and NIBBLE_DEEPLAB_ENCODER
UNET_BASE_CHANNELS = 64      # = NIBBLE_UNET_BASE_CHANNELS
UNET_BILINEAR = False        # = NIBBLE_UNET_BILINEAR
EPOCHS = {"unet": 15, "attention_unet": 10, "deeplabv3plus": 10}
BATCH_SIZE = 16              # halved automatically if the GPU runs out of memory
LR = 3e-4
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.1           # part of the official train split held out for picking the best epoch
TIME_LIMIT_MINUTES = 75      # training stops early (and still evaluates + saves) after this
QUICK_TRAIN_IMAGES = 200
QUICK_TEST_IMAGES = 50
SEED = 42
RESUME = True                # continue from the last saved epoch if a checkpoint exists
COLAB_SAVE_TO_DRIVE = False  # Colab only: save outputs to Google Drive (survives disconnects)
DATA_SOURCE = "auto"         # "auto" | "huggingface" | "folder"
HF_DATASET = "EduardoPacheco/FoodSeg103"
FOLDER_DATASET_ROOT = None   # e.g. "/kaggle/input/foodseg103/FoodSeg103/Images" (folder mode)

assert MODEL_KEY in ("unet", "attention_unet", "deeplabv3plus"), f"Unknown MODEL_KEY {MODEL_KEY!r}"
print(f"Model: {MODEL_KEY} | quick run: {QUICK_RUN}")
"""),
        md("## 1. Environment: install packages, check the GPU, choose folders"),
        code("""
import importlib.util, importlib.metadata, os, subprocess, sys, time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # silence the version check
IN_KAGGLE = os.path.exists("/kaggle/working")
try:  # Kaggle images also ship the google.colab package, so check Kaggle first
    IN_COLAB = not IN_KAGGLE and importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
    IN_COLAB = False


def pip_install(*specs):
    print("pip install", *specs)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *specs])


def installed_version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


# segmentation-models-pytorch is pinned to the exact version the backend uses, so the layer
# names (and therefore the checkpoint keys) are identical.
if installed_version("segmentation-models-pytorch") != "0.6.0":
    pip_install("segmentation-models-pytorch==0.6.0")
for module, dist in [("albumentations", "albumentations"), ("datasets", "datasets"),
                     ("matplotlib", "matplotlib"), ("tqdm", "tqdm"), ("cv2", "opencv-python-headless")]:
    if importlib.util.find_spec(module) is None:
        pip_install(dist)

print("Running on:", "Kaggle" if IN_KAGGLE else "Colab" if IN_COLAB else "local machine")
print("segmentation-models-pytorch", installed_version("segmentation-models-pytorch"))
"""),
        code("""
import csv, json, math, random, shutil, tempfile, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    try:  # Kaggle's P100 does not work with recent PyTorch builds: catch that early
        (torch.ones(8, device="cuda") * 2).sum().item()
    except Exception as exc:
        raise RuntimeError(
            f"The GPU ({gpu_name}) is not usable with this PyTorch build ({exc}). "
            "On Kaggle choose Accelerator = 'GPU T4 x2' instead of P100."
        ) from exc
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {gpu_name} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
else:
    gpu_name = "CPU"
    msg = ("No GPU found. Kaggle: Settings > Accelerator > GPU T4 x2. "
           "Colab: Runtime > Change runtime type > T4 GPU.")
    if not QUICK_RUN:
        raise RuntimeError(msg + " Full training on a CPU would take days.")
    print("WARNING:", msg, "Continuing on CPU because QUICK_RUN = True.")
USE_AMP = DEVICE.type == "cuda"

if IN_KAGGLE:
    OUTPUT_DIR = Path("/kaggle/working/nibble_outputs")
elif IN_COLAB and COLAB_SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = Path("/content/drive/MyDrive/nibble_outputs")
elif IN_COLAB:
    OUTPUT_DIR = Path("/content/nibble_outputs")
else:
    OUTPUT_DIR = Path("nibble_outputs").resolve()
CACHE_DIR = Path(tempfile.gettempdir()) / "nibble_cache"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
for d in (OUTPUT_DIR, CACHE_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)
RUN_TAG = f"{MODEL_KEY}{'_quick' if QUICK_RUN else ''}"
print("Outputs ->", OUTPUT_DIR)
print("Cache   ->", CACHE_DIR)
"""),
        md("""
## 2. Model code (copied verbatim from `backend/app/ml/architectures.py`)

Do not edit this cell. It is generated from the backend so the saved weights match it exactly.
"""),
        code(ARCH_MARKER + arch_source),
        code(
            """
if "." not in sys.path:
    sys.path.insert(0, ".")
import nibble_arch
importlib.reload(nibble_arch)
from nibble_arch import build_model, count_params

CLASS_NAMES = """
            + json.dumps(names)
            + """
CLASS_COLORS = """
            + json.dumps(colors)
            + """
assert len(CLASS_NAMES) == NUM_CLASSES
PALETTE = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in CLASS_COLORS], dtype=np.uint8)
PALETTE[0] = (0, 0, 0)
print("Model code loaded:", nibble_arch.MODEL_KEYS)
"""
        ),
        md("""
## 3. Data: FoodSeg103

* **Hugging Face** `EduardoPacheco/FoodSeg103` (default, no login needed): `train` = official
  train split (4,983 images), `validation` = the official **test** split (2,135 images).
  Masks are PNGs whose pixel values are the class ids 0–103.
* **Folder mode** (optional): the official FoodSeg103 layout `Images/img_dir/{train,test}` +
  `Images/ann_dir/{train,test}`, e.g. a Kaggle dataset. `auto` uses it if found under
  `/kaggle/input`.

Images are resized once to `INPUT_SIZE × INPUT_SIZE`, exactly like the backend does before
inference, and cached as `.npy` files, so every epoch is fast.
"""),
        code("""
IGNORE_INDEX = 255


def find_folder_root():
    if FOLDER_DATASET_ROOT:
        return Path(FOLDER_DATASET_ROOT)
    if not Path("/kaggle/input").exists():
        return None
    for img_dir in Path("/kaggle/input").rglob("img_dir"):
        root = img_dir.parent
        if (root / "img_dir" / "train").is_dir() and (root / "ann_dir" / "train").is_dir():
            return root
    return None


folder_root = find_folder_root() if DATA_SOURCE in ("auto", "folder") else None
if DATA_SOURCE == "folder" and folder_root is None:
    raise FileNotFoundError("DATA_SOURCE='folder' but no img_dir/ann_dir folders were found. "
                            "Set FOLDER_DATASET_ROOT or use DATA_SOURCE='huggingface'.")
USE_FOLDER = folder_root is not None
print("Data source:", f"folder {folder_root}" if USE_FOLDER else f"Hugging Face {HF_DATASET}")


def load_split(split, limit=None):
    \"\"\"Return a list of (load_image, load_mask) callables, or an HF dataset, plus its length.\"\"\"
    if USE_FOLDER:
        sub = "train" if split == "train" else "test"
        imgs = sorted(p for p in (folder_root / "img_dir" / sub).iterdir()
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        pairs = [(p, folder_root / "ann_dir" / sub / (p.stem + ".png")) for p in imgs]
        pairs = [pr for pr in pairs if pr[1].exists()]
        return pairs[:limit] if limit else pairs
    from datasets import load_dataset
    hf_split = "train" if split == "train" else "validation"  # HF "validation" = official test
    if limit:  # stream only what we need for a quick run
        ds = load_dataset(HF_DATASET, split=hf_split, streaming=True)
        return list(ds.take(limit))
    return load_dataset(HF_DATASET, split=hf_split)


def to_arrays(example):
    if USE_FOLDER:
        img_path, mask_path = example
        image = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    else:
        image = np.asarray(example["image"].convert("RGB"))
        mask = np.asarray(example["label"])
    if mask.ndim == 3:
        mask = mask[..., 0]
    image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.uint8), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    mask[mask >= NUM_CLASSES] = IGNORE_INDEX  # never expected, but never crash on it
    return image, mask


def build_cache(split, limit=None):
    tag = f"{'folder' if USE_FOLDER else 'hf'}_{split}_{INPUT_SIZE}_{limit or 'all'}"
    img_path, mask_path, done = (CACHE_DIR / f"{tag}_img.npy", CACHE_DIR / f"{tag}_mask.npy",
                                 CACHE_DIR / f"{tag}.done")
    if done.exists():
        print(f"{split}: using cached arrays ({tag})")
        return img_path, mask_path
    data = load_split(split, limit)
    n = len(data)
    imgs = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=(n, INPUT_SIZE, INPUT_SIZE, 3))
    masks = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=(n, INPUT_SIZE, INPUT_SIZE))
    for i in tqdm(range(n), desc=f"Preparing {split} ({n} images)"):
        imgs[i], masks[i] = to_arrays(data[i])
    imgs.flush(); masks.flush()
    del imgs, masks
    done.write_text("ok")
    return img_path, mask_path


t0 = time.time()
TRAIN_FILES = build_cache("train", QUICK_TRAIN_IMAGES if QUICK_RUN else None)
TEST_FILES = build_cache("test", QUICK_TEST_IMAGES if QUICK_RUN else None)
n_train_total = len(np.load(TRAIN_FILES[1], mmap_mode="r"))
n_test = len(np.load(TEST_FILES[1], mmap_mode="r"))
perm = np.random.default_rng(SEED).permutation(n_train_total)
n_val = max(1, int(round(n_train_total * VAL_FRACTION)))
VAL_IDX, TRAIN_IDX = np.sort(perm[:n_val]), np.sort(perm[n_val:])
print(f"train {len(TRAIN_IDX)} | val {len(VAL_IDX)} (held out from train) | test {n_test} "
      f"| prepared in {time.time() - t0:.0f}s")
"""),
        code("""
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_augment():
    try:
        import albumentations as A
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.8, 1.2), rotate=(-15, 15), translate_percent=(-0.05, 0.05), p=0.7),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.6),
        ])
    except Exception as exc:  # any albumentations API/version problem -> simple flips only
        print("WARNING: albumentations unavailable, using flips only:", exc)
        return None


AUGMENT = make_augment()


class FoodSegDataset(torch.utils.data.Dataset):
    def __init__(self, files, indices, augment):
        self.files, self.indices, self.augment = files, np.asarray(indices), augment
        self.images = self.masks = None  # opened lazily in each worker (memmap)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(self.files[0], mmap_mode="r")
            self.masks = np.load(self.files[1], mmap_mode="r")
        j = self.indices[i]
        image, mask = np.array(self.images[j]), np.array(self.masks[j])
        if self.augment:
            if AUGMENT is not None:
                out = AUGMENT(image=image, mask=mask)
                image, mask = out["image"], out["mask"]
            elif random.random() < 0.5:
                image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
        x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD  # same as the backend
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


NUM_WORKERS = 0 if os.name == "nt" else min(4, os.cpu_count() or 2)
train_ds = FoodSegDataset(TRAIN_FILES, TRAIN_IDX, augment=True)
val_ds = FoodSegDataset(TRAIN_FILES, VAL_IDX, augment=False)
test_ds = FoodSegDataset(TEST_FILES, np.arange(n_test), augment=False)
x, y = train_ds[0]
print("sample:", tuple(x.shape), x.dtype, "| mask", tuple(y.shape), "classes", torch.unique(y).tolist()[:10])
"""),
        md("## 4. Model, loss, optimiser"),
        code("""
def create_model(pretrained=True):
    kwargs = dict(unet_base_channels=UNET_BASE_CHANNELS, unet_bilinear=UNET_BILINEAR,
                  attention_unet_encoder=ENCODER, deeplab_encoder=ENCODER)
    if MODEL_KEY == "unet" or not pretrained:
        return build_model(MODEL_KEY, NUM_CLASSES, **kwargs)
    try:
        return build_model(MODEL_KEY, NUM_CLASSES, encoder_weights="imagenet", **kwargs)
    except Exception as exc:  # no internet / download blocked -> still train, just from scratch
        print(f"WARNING: could not download ImageNet weights ({exc}).\\n"
              "Kaggle: Settings > Internet > On. Training the encoder from scratch instead.")
        return build_model(MODEL_KEY, NUM_CLASSES, **kwargs)


import segmentation_models_pytorch as smp

model = create_model().to(DEVICE)
N_PARAMS = count_params(model)
print(f"{MODEL_KEY}: {N_PARAMS / 1e6:.1f}M parameters")

ce_loss = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True, ignore_index=IGNORE_INDEX)


def criterion(logits, target):
    logits = logits.float()
    return ce_loss(logits, target) + dice_loss(logits, target)


def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=USE_AMP)


def fits_in_memory(bs):
    \"\"\"One forward/backward pass with a dummy batch to check the batch size fits.\"\"\"
    if DEVICE.type != "cuda":
        return True
    try:
        model.train()
        xb = torch.randn(bs, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
        yb = torch.randint(0, NUM_CLASSES, (bs, INPUT_SIZE, INPUT_SIZE), device=DEVICE)
        with autocast():
            loss = criterion(model(xb), yb)
        loss.backward()
        model.zero_grad(set_to_none=True)
        return True
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return False


while BATCH_SIZE > 2 and not fits_in_memory(BATCH_SIZE):
    BATCH_SIZE //= 2
    print("Out of GPU memory, trying batch size", BATCH_SIZE)
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
print("Batch size:", BATCH_SIZE)

loader_kw = dict(num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda",
                 persistent_workers=NUM_WORKERS > 0)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                           drop_last=len(train_ds) > BATCH_SIZE, **loader_kw)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)

NUM_EPOCHS = 1 if QUICK_RUN else EPOCHS[MODEL_KEY]
total_steps = NUM_EPOCHS * len(train_loader)
warmup_steps = max(1, min(300, total_steps // 10))


def lr_lambda(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler = make_scaler()
print(f"{NUM_EPOCHS} epochs x {len(train_loader)} steps, warmup {warmup_steps} steps")
"""),
        md("## 5. Train (checkpoints every epoch, keeps the best by validation mIoU)"),
        code("""
def confusion_update(conf, pred, target):
    valid = target != IGNORE_INDEX
    idx = target[valid] * NUM_CLASSES + pred[valid]
    conf += torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def scores(conf):
    conf = conf.double()
    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    iou = torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))
    present = union > 0
    miou = iou[present].mean().item() if present.any() else 0.0
    pixel_acc = (tp.sum() / conf.sum().clamp(min=1)).item()
    return miou, pixel_acc, iou.cpu().numpy(), conf.sum(1).cpu().numpy()


@torch.no_grad()
def evaluate(loader, desc="eval"):
    model.eval()
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=DEVICE)
    total, n = 0.0, 0
    for xb, yb in tqdm(loader, desc=desc, leave=False):
        xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
        with autocast():
            logits = model(xb)
        total += criterion(logits, yb).item() * xb.size(0)
        n += xb.size(0)
        confusion_update(conf, logits.argmax(1), yb)
    miou, acc, iou, support = scores(conf)
    return total / max(n, 1), miou, acc, iou, support


def train_one_epoch(epoch):
    model.train()
    total, n = 0.0, 0
    bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{NUM_EPOCHS}", leave=False)
    for xb, yb in bar:
        xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            print("WARNING: non-finite loss, skipping batch")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * xb.size(0)
        n += xb.size(0)
        bar.set_postfix(loss=f"{total / max(n, 1):.3f}")
    return total / max(n, 1)


BEST_PATH = OUTPUT_DIR / f"{RUN_TAG}.pth"
LAST_PATH = CKPT_DIR / f"{RUN_TAG}_last.pth"
history, best_miou, start_epoch = [], -1.0, 0
CONFIG = dict(model=MODEL_KEY, input_size=INPUT_SIZE, num_classes=NUM_CLASSES, encoder=ENCODER,
              unet_base_channels=UNET_BASE_CHANNELS, unet_bilinear=UNET_BILINEAR, quick=QUICK_RUN)

if RESUME and LAST_PATH.exists():
    ckpt = torch.load(LAST_PATH, map_location=DEVICE, weights_only=False)
    if ckpt.get("config") == CONFIG:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history, best_miou, start_epoch = ckpt["history"], ckpt["best_miou"], ckpt["epoch"] + 1
        print(f"Resumed from {LAST_PATH.name}: epoch {start_epoch}/{NUM_EPOCHS}, best mIoU {best_miou:.4f}")
    else:
        print("Found a checkpoint with different settings, starting fresh.")

session_start = time.time()
for epoch in range(start_epoch, NUM_EPOCHS):
    t_epoch = time.time()
    train_loss = train_one_epoch(epoch)
    val_loss, val_miou, val_acc, _, _ = evaluate(val_loader, "validate")
    secs = time.time() - t_epoch
    history.append(dict(epoch=epoch + 1, train_loss=round(train_loss, 5), val_loss=round(val_loss, 5),
                        val_miou=round(val_miou, 5), val_pixel_acc=round(val_acc, 5),
                        lr=optimizer.param_groups[0]["lr"], epoch_seconds=round(secs, 1)))
    improved = val_miou > best_miou
    if improved:
        best_miou = val_miou
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, BEST_PATH)
    torch.save(dict(model_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                    history=history, best_miou=best_miou, config=CONFIG), LAST_PATH)
    remaining = (NUM_EPOCHS - epoch - 1) * secs
    print(f"epoch {epoch + 1:2d}/{NUM_EPOCHS} | train loss {train_loss:.3f} | val loss {val_loss:.3f} "
          f"| val mIoU {val_miou:.4f} | pixel acc {val_acc:.4f} | {secs / 60:.1f} min"
          f"{' | best, saved' if improved else ''} | ~{remaining / 60:.0f} min left")
    elapsed_min = (time.time() - session_start) / 60
    if epoch + 1 < NUM_EPOCHS and elapsed_min + secs / 60 > TIME_LIMIT_MINUTES:
        print(f"Stopping early: TIME_LIMIT_MINUTES={TIME_LIMIT_MINUTES} would be exceeded. "
              "Re-run all cells later to continue from the checkpoint.")
        break

if not BEST_PATH.exists():  # e.g. resumed a finished run whose best file was deleted
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, BEST_PATH)
print(f"Best validation mIoU: {best_miou:.4f} -> {BEST_PATH}")
"""),
        md("## 6. Evaluate the best checkpoint on the official test split"),
        code("""
# Reload exactly like the backend does: fresh model with no downloaded weights + strict load.
best_state = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
model = create_model(pretrained=False)
model.load_state_dict(best_state, strict=True)
model = model.to(DEVICE)
print("Strict load into a fresh backend-style model: OK")

test_loss, test_miou, test_acc, test_iou, test_support = evaluate(test_loader, "test")
print(f"TEST  mIoU {test_miou:.4f} | pixel accuracy {test_acc:.4f} | loss {test_loss:.3f}")

# Average inference time: one image (batch of 1) at INPUT_SIZE, fp32, after warm-up.
model.eval()
timing_images = [test_ds[i][0] for i in range(min(50, len(test_ds)))]
with torch.inference_mode():
    for xb in timing_images[:5]:
        model(xb.unsqueeze(0).to(DEVICE))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for xb in timing_images:
        xb = xb.unsqueeze(0).to(DEVICE)
        t = time.perf_counter()
        model(xb)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
AVG_MS = float(np.mean(times))
print(f"Average inference: {AVG_MS:.1f} ms per image on {gpu_name}")

with open(OUTPUT_DIR / f"per_class_iou_{RUN_TAG}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["class_id", "name", "iou", "test_pixels"])
    for cid in range(NUM_CLASSES):
        iou = "" if np.isnan(test_iou[cid]) else round(float(test_iou[cid]), 5)
        w.writerow([cid, CLASS_NAMES[cid], iou, int(test_support[cid])])
ranked = sorted(((v, CLASS_NAMES[i]) for i, v in enumerate(test_iou) if not np.isnan(v)), reverse=True)
print("Best classes :", ", ".join(f"{n} {v:.2f}" for v, n in ranked[:5]))
print("Worst classes:", ", ".join(f"{n} {v:.2f}" for v, n in ranked[-5:]))
"""),
        md("## 7. Save metrics, curves and sample predictions"),
        code("""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image as ShowImage, display

# metrics.json: exactly the backend's format (backend/weights/metrics.example.json)
entry = {"miou": round(test_miou, 4), "pixel_acc": round(test_acc, 4), "avg_inference_ms": round(AVG_MS, 1)}
if not QUICK_RUN:  # quick-run numbers are meaningless, keep them out of metrics.json
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics[MODEL_KEY] = entry
    metrics_path.write_text(json.dumps(metrics, indent=2))
(OUTPUT_DIR / f"metrics_{RUN_TAG}.json").write_text(json.dumps({MODEL_KEY: entry}, indent=2))
report = dict(CONFIG, params=N_PARAMS, best_val_miou=round(best_miou, 5), test_miou=round(test_miou, 5),
              test_pixel_acc=round(test_acc, 5), avg_inference_ms=round(AVG_MS, 2), device=gpu_name,
              batch_size=BATCH_SIZE, epochs_trained=len(history), lr=LR, weight_decay=WEIGHT_DECAY,
              train_images=len(TRAIN_IDX), val_images=len(VAL_IDX), test_images=n_test)
(OUTPUT_DIR / f"report_{RUN_TAG}.json").write_text(json.dumps(report, indent=2))
print(json.dumps({MODEL_KEY: entry}, indent=2))

# Training curves (CSV + PNG)
with open(OUTPUT_DIR / f"history_{RUN_TAG}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
    w.writeheader()
    w.writerows(history)
ep = [h["epoch"] for h in history]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
ax1.plot(ep, [h["val_loss"] for h in history], marker="o", label="validation")
ax1.set(title=f"{MODEL_KEY}: loss (CE + Dice)", xlabel="epoch", ylabel="loss"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(ep, [h["val_miou"] for h in history], marker="o", color="tab:green", label="val mIoU")
ax2.plot(ep, [h["val_pixel_acc"] for h in history], marker="o", color="tab:orange", label="val pixel acc")
ax2.set(title=f"{MODEL_KEY}: validation metrics", xlabel="epoch", ylim=(0, 1)); ax2.legend(); ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"curves_{RUN_TAG}.png", dpi=130)
plt.close(fig)

# Sample predictions vs ground truth
n_samples = min(6, len(test_ds))
pick = np.linspace(0, len(test_ds) - 1, n_samples).astype(int)
raw_images = np.load(TEST_FILES[0], mmap_mode="r")
fig, axes = plt.subplots(n_samples, 3, figsize=(9, 3 * n_samples), squeeze=False)
model.eval()
for row, i in enumerate(pick):
    xb, yb = test_ds[i]
    with torch.inference_mode():
        pred = model(xb.unsqueeze(0).to(DEVICE)).argmax(1)[0].cpu().numpy()
    gt = yb.numpy().copy(); gt[gt == IGNORE_INDEX] = 0
    for ax, img, title in zip(axes[row], [np.array(raw_images[i]), PALETTE[gt], PALETTE[pred]],
                              ["image", "ground truth", "prediction"]):
        ax.imshow(img); ax.set_title(title, fontsize=9); ax.axis("off")
    names = [CLASS_NAMES[c] for c in np.unique(pred) if c != 0][:4]
    axes[row][2].set_title("prediction: " + (", ".join(names) or "background"), fontsize=8)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"samples_{RUN_TAG}.png", dpi=110)
plt.close(fig)

display(ShowImage(filename=str(OUTPUT_DIR / f"curves_{RUN_TAG}.png")))
display(ShowImage(filename=str(OUTPUT_DIR / f"samples_{RUN_TAG}.png")))
"""),
        md("## 8. Package the outputs"),
        code("""
# The backend expects <model>.pth. Quick runs are saved as <model>_quick.pth so they can't be
# mistaken for real weights.
zip_path = OUTPUT_DIR / f"nibble_{RUN_TAG}_outputs.zip"
files = [BEST_PATH, OUTPUT_DIR / f"metrics_{RUN_TAG}.json", OUTPUT_DIR / f"report_{RUN_TAG}.json",
         OUTPUT_DIR / f"history_{RUN_TAG}.csv", OUTPUT_DIR / f"curves_{RUN_TAG}.png",
         OUTPUT_DIR / f"samples_{RUN_TAG}.png", OUTPUT_DIR / f"per_class_iou_{RUN_TAG}.csv"]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        zf.write(p, p.name)
print(f"Saved {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")

SIZE_VAR = {"unet": "NIBBLE_UNET_INPUT_SIZE", "attention_unet": "NIBBLE_ATTENTION_UNET_INPUT_SIZE",
            "deeplabv3plus": "NIBBLE_DEEPLAB_INPUT_SIZE"}[MODEL_KEY]
SIZE_HINT = (
    "Backend settings: none needed (256 px is the backend default)." if INPUT_SIZE == 256 else
    f"Backend setting needed: add this line to Nibble's backend/.env\\n  {SIZE_VAR}={INPUT_SIZE}"
)

print(f\"\"\"
================ DONE: {MODEL_KEY} ================
test mIoU {test_miou:.4f} | pixel acc {test_acc:.4f} | {AVG_MS:.1f} ms/image | {N_PARAMS / 1e6:.1f}M params
{'QUICK RUN: this only checked the pipeline. Set QUICK_RUN = False and run all cells again.' if QUICK_RUN else ''}
Next steps:
  1. Download {zip_path.name}
  2. Copy {MODEL_KEY}.pth and metrics_{MODEL_KEY}.json into Nibble's backend/weights/
  3. Run:  python scripts/verify_weights.py
{SIZE_HINT}
\"\"\")

if IN_COLAB and not COLAB_SAVE_TO_DRIVE:
    try:
        from google.colab import files as colab_files
        colab_files.download(str(zip_path))
    except Exception as exc:
        print("Automatic download failed, use the Files panel on the left instead:", exc)
"""),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build()
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i:02d}"
    OUT.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
