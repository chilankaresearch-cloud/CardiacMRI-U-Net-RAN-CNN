import os
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from tqdm.auto import tqdm

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from plot_utils import plot_training_metrics,plot_confusion_matrix_and_report,plot_roc_curve
warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURATION  
# =============================================================================
ROOT       = "database"
TRAIN_DIR  = f"{ROOT}/training"
TEST_DIR   = f"{ROOT}/testing"
OUT_DIR    = Path("outputs")

IMG_SIZE        = 256
TARGET_SPACING  = 1.25        
MEDIAN_K        = 3          
MAX_SLICES_PER_VOLUME = None  
NUM_SEG_CLASSES = 4           # 0=BG, 1=RV, 2=MYO, 3=LV  (ACDC label convention)

LEARNING_RATE = 1e-3          # Adam
EPOCHS        = 150
BATCH_SIZE    = 16            
VAL_FRACTION  = 0.2           
SEED          = 42

UNET_BASE     = 32            
POSTPROCESS   = True          
SEG_CLASS_WEIGHTS = (1.0, 2.0, 2.0, 2.0)   
PRED_BATCH    = 64           
USE_MIXED_PRECISION = True   

GROUPS  = ["NOR", "MINF", "DCM", "HCM", "RV"]         
DISPLAY = {"NOR": "NOR", "MINF": "MINF", "DCM": "DCM", "HCM": "HCM", "RV": "ARV"}
FULLNAME = {"NOR": "Normal", "MINF": "Myocardial Infarction",
            "DCM": "Dilated Cardiomyopathy", "HCM": "Hypertrophic Cardiomyopathy",
            "RV": "Abnormal Right Ventricle"}


MASK_CMAP    = "jet"          
MASK_NAMES   = ["Background (BG)", "Right Ventricle (RV)", "Myocardium (MYO)", "Left Ventricle (LV)"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =============================================================================
# 1. PLOT STYLE  -> Times New Roman, bold, larger fonts
# =============================================================================
def setup_plot_style():

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
                 "TeX Gyre Termes", "FreeSerif", "DejaVu Serif"]:
        if name in available:
            chosen = name
            break
    else:
        chosen = "serif"

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [chosen],
        "font.weight": "bold",
        "font.size": 18,
        "axes.titlesize": 22,
        "axes.titleweight": "bold",
        "axes.labelsize": 20,
        "axes.labelweight": "bold",
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "figure.titlesize": 28,
        "figure.titleweight": "bold",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# =============================================================================
# 2. DATA DISCOVERY + PREPROCESSING
#    resize (isotropic resample + crop/pad to 256x256) -> median denoise -> Z-score
# =============================================================================
def _find_file(folder, stem):
    for ext in (".nii.gz", ".nii"):
        p = folder / f"{stem}{ext}"
        if p.exists():
            return str(p)
    return None


def _parse_info_cfg(path):
    info = {}
    if not path.exists():
        return info
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def discover_records(data_dir):
    records = []
    for pdir in sorted(Path(data_dir).glob("patient*")):
        info = _parse_info_cfg(pdir / "Info.cfg")
        group = info.get("Group")
        if group not in GROUPS:
            continue
        for phase in ("ED", "ES"):
            if phase not in info:
                continue
            stem = f"{pdir.name}_frame{int(info[phase]):02d}"
            img, gt = _find_file(pdir, stem), _find_file(pdir, stem + "_gt")
            if img and gt:
                records.append(dict(pid=pdir.name, group=group, phase=phase, img=img, gt=gt))
    return records


def center_crop_or_pad(a, size=IMG_SIZE):
    h, w = a.shape
    sy, sx = max((h - size) // 2, 0), max((w - size) // 2, 0)
    a = a[sy:sy + min(h, size), sx:sx + min(w, size)]
    h2, w2 = a.shape
    out = np.zeros((size, size), dtype=a.dtype)
    oy, ox = (size - h2) // 2, (size - w2) // 2
    out[oy:oy + h2, ox:ox + w2] = a
    return out


def resample_and_fit(a, spacing, is_mask=False):
    new_r = max(1, int(round(a.shape[0] * spacing[0] / TARGET_SPACING)))
    new_c = max(1, int(round(a.shape[1] * spacing[1] / TARGET_SPACING)))
    if is_mask:
        a = cv2.resize(a.astype(np.uint8), (new_c, new_r), interpolation=cv2.INTER_NEAREST)
    else:
        a = cv2.resize(a.astype(np.float32), (new_c, new_r), interpolation=cv2.INTER_LINEAR)
    return center_crop_or_pad(a, IMG_SIZE)


def preprocess_steps(raw2d, spacing):

    resized = resample_and_fit(raw2d, spacing)                                   # Eq.(1)
    denoised = cv2.medianBlur(np.ascontiguousarray(resized, dtype=np.float32), MEDIAN_K)  # Eq.(3)
    zscore = (denoised - denoised.mean()) / (denoised.std() + 1e-8)              # Eq.(2)
    return dict(original=raw2d, resized=resized, denoised=denoised, zscore=zscore.astype(np.float32))


def _choose_slices(msk3d):
    labelled = [k for k in range(msk3d.shape[2]) if msk3d[:, :, k].any()]
    if MAX_SLICES_PER_VOLUME is None or len(labelled) <= MAX_SLICES_PER_VOLUME:
        return labelled
    idx = np.unique(np.linspace(0, len(labelled) - 1, MAX_SLICES_PER_VOLUME).astype(int))
    return [labelled[i] for i in idx]


def build_slice_set(records, desc=""):
    """Returns X (N,256,256,1) Z-scored, Y (N,256,256) uint8 labels, meta (list of dict)."""
    X, Y, meta = [], [], []
    for r in tqdm(records, desc=desc):
        img_nii, gt_nii = nib.load(r["img"]), nib.load(r["gt"])
        vol = img_nii.get_fdata().astype(np.float32)
        msk = np.rint(gt_nii.get_fdata()).astype(np.uint8)
        spacing = img_nii.header.get_zooms()[:2]
        for k in _choose_slices(msk):
            X.append(preprocess_steps(vol[:, :, k], spacing)["zscore"][..., None])
            Y.append(resample_and_fit(msk[:, :, k], spacing, is_mask=True))
            meta.append(dict(pid=r["pid"], group=r["group"], phase=r["phase"], k=k,
                             img=r["img"], gt=r["gt"], spacing=tuple(spacing)))
    return np.asarray(X, np.float32), np.asarray(Y, np.uint8), meta


# =============================================================================
# 3. AUGMENTATION (training only): rotation, translation, zoom, mild intensity change
#    No vertical / horizontal flips (keeps anatomical orientation).
# =============================================================================
def augment_pair(img, msk=None, rot=15, shift=0.05, zoom=0.10):
    h, w = img.shape
    angle = np.random.uniform(-rot, rot)
    scale = np.random.uniform(1 - zoom, 1 + zoom)
    tx, ty = np.random.uniform(-shift, shift, 2) * w
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img = np.ascontiguousarray(img, dtype=np.float32)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=float(img.min()))
    out = out * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.1, 0.1)
    if msk is not None:
        msk = cv2.warpAffine(np.ascontiguousarray(msk, dtype=np.uint8), M, (w, h),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.astype(np.float32), msk


class SliceSequence(keras.utils.Sequence):
    """mode='seg': Y = integer masks -> one-hot.  mode='cls': Y = one-hot class labels."""

    def __init__(self, X, Y, mode, batch_size=BATCH_SIZE, augment=False, **kw):
        super().__init__(**kw)
        self.X, self.Y, self.mode = X, Y, mode
        self.bs, self.augment = batch_size, augment
        self.idx = np.arange(len(X))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.X) / self.bs))

    def on_epoch_end(self):
        if self.augment:
            np.random.shuffle(self.idx)

    def __getitem__(self, i):
        b = self.idx[i * self.bs:(i + 1) * self.bs]
        xb, yb = self.X[b].copy(), self.Y[b].copy()
        if self.augment:
            for j in range(len(b)):
                if self.mode == "seg":
                    xb[j, ..., 0], yb[j] = augment_pair(xb[j, ..., 0], yb[j])
                else:
                    xb[j, ..., 0], _ = augment_pair(xb[j, ..., 0])
        if self.mode == "seg":
            yb = keras.utils.to_categorical(yb, NUM_SEG_CLASSES).astype(np.float32)
        return xb, yb


# =============================================================================
# 4. U-NET SEGMENTATION (4 classes: BG, RV, MYO, LV)
# =============================================================================

def conv_block(x, num_filters):
    x = layers.Conv2D(num_filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(num_filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def attention_gate(g, x, num_filters):
    wg = layers.Conv2D(num_filters, (1, 1), padding="same")(g)
    wg = layers.BatchNormalization()(wg)

    wx = layers.Conv2D(num_filters, (1, 1), padding="same")(x)
    wx = layers.BatchNormalization()(wx)

    psi = layers.Add()([wg, wx])
    psi = layers.Activation("relu")(psi)
    psi = layers.Conv2D(1, (1, 1), padding="same")(psi)
    psi = layers.BatchNormalization()(psi)
    psi = layers.Activation("sigmoid")(psi)

    return layers.Multiply()([x, psi])


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1), base=UNET_BASE):
    """
    U-Net.
    Output: (256, 256, 4) softmax probabilities for BG, RV, MYO, and LV.
    """
    inputs = layers.Input(shape=input_shape)

    f1, f2, f3, f4, f5 = (base, base * 2, base * 4, base * 8, base * 16)

    # Encoder
    c1 = conv_block(inputs, f1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, f2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, f3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, f4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    c5 = conv_block(p4, f5)

    u6 = layers.Conv2DTranspose(f4, (2, 2), strides=(2, 2), padding="same")(c5)
    a6 = attention_gate(g=u6, x=c4, num_filters=f4 // 2)
    u6 = layers.concatenate([u6, a6])
    c6 = conv_block(u6, f4)

    u7 = layers.Conv2DTranspose(f3, (2, 2), strides=(2, 2), padding="same")(c6)
    a7 = attention_gate(g=u7, x=c3, num_filters=f3 // 2)
    u7 = layers.concatenate([u7, a7])
    c7 = conv_block(u7, f3)

    u8 = layers.Conv2DTranspose(f2, (2, 2), strides=(2, 2), padding="same")(c7)
    a8 = attention_gate(g=u8, x=c2, num_filters=f2 // 2)
    u8 = layers.concatenate([u8, a8])
    c8 = conv_block(u8, f2)

    u9 = layers.Conv2DTranspose(f1, (2, 2), strides=(2, 2), padding="same")(c8)
    a9 = attention_gate(g=u9, x=c1, num_filters=f1 // 2)
    u9 = layers.concatenate([u9, a9])
    c9 = conv_block(u9, f1)

    # Four-class output required by the rest of the pipeline.
    outputs = layers.Conv2D(
        NUM_SEG_CLASSES, (1, 1), activation="softmax", dtype="float32"
    )(c9)

    return keras.Model(inputs, outputs, name="attention_unet")


def dice_loss(y_true, y_pred, smooth=1e-5):
    inter = tf.reduce_sum(y_true * y_pred, axis=(1, 2))
    denom = tf.reduce_sum(y_true, axis=(1, 2)) + tf.reduce_sum(y_pred, axis=(1, 2))
    return 1.0 - tf.reduce_mean((2.0 * inter + smooth) / (denom + smooth))


def fg_dice_loss_batch(y_true, y_pred, smooth=1.0):
    """Dice over RV/MYO/LV only, accumulated over the whole batch (stable for small / absent structures)."""
    t, p = y_true[..., 1:], y_pred[..., 1:]
    inter = tf.reduce_sum(t * p, axis=(0, 1, 2))
    denom = tf.reduce_sum(t, axis=(0, 1, 2)) + tf.reduce_sum(p, axis=(0, 1, 2))
    return 1.0 - tf.reduce_mean((2.0 * inter + smooth) / (denom + smooth))


def seg_loss(y_true, y_pred):
    w = tf.reduce_sum(y_true * tf.constant(SEG_CLASS_WEIGHTS, dtype=tf.float32), axis=-1)
    ce = tf.reduce_mean(keras.losses.categorical_crossentropy(y_true, y_pred) * w)
    return ce + fg_dice_loss_batch(y_true, y_pred)


def keep_largest_cc(mask):
    out = np.zeros_like(mask)
    for c in range(1, NUM_SEG_CLASSES):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8), connectivity=8)
        if n > 1:
            out[lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] = c
    return out


def predict_masks(unet, X, batch_size=PRED_BATCH, postprocess=None):
    probs = unet.predict(X, batch_size=batch_size, verbose=0)
    masks = probs.argmax(-1).astype(np.uint8)                  # Eq.(8) argmax
    if POSTPROCESS if postprocess is None else postprocess:
        masks = np.stack([keep_largest_cc(m) for m in masks])
    return masks


def dice_per_class(y_true, y_pred):
    res = {}
    for c, name in zip(range(1, 4), ["RV", "MYO", "LV"]):
        t, p = (y_true == c), (y_pred == c)
        den = t.sum() + p.sum()
        res[name] = 2.0 * (t & p).sum() / den if den else np.nan
    return res


# =============================================================================
# 5. REGION-AWARE NORMALIZATION (RAN)   
# =============================================================================
def region_aware_norm(img, mask, n_regions=NUM_SEG_CLASSES, eps=1e-6, min_pixels=5):
    out = np.zeros_like(img, dtype=np.float32)
    for r in range(n_regions):
        m = mask == r
        if m.sum() < min_pixels:
            continue
        vals = img[m]
        mu, sigma = vals.mean(), vals.std()                  
        out[m] = (vals - mu) / (sigma + eps)                
    return out


def build_ran_set(X, masks):
    out = np.zeros_like(X, dtype=np.float32)
    for i in range(len(X)):
        out[i, ..., 0] = region_aware_norm(X[i, ..., 0], masks[i])
    return out


# =============================================================================
# 6. CNN FEATURE EXTRACTOR + CLASSIFIER (Normal / Abnormal)
# =============================================================================
def build_classifier(input_shape=(IMG_SIZE, IMG_SIZE, 1)):
    inp = layers.Input(input_shape)
    x = inp
    for f in (32, 64, 128, 256):                               # Eq.(12)-(13): Conv + ReLU + MaxPool
        x = conv_block(x, f)
        x = layers.MaxPooling2D(2, name="feature_map" if f == 256 else None)(x)
    x = layers.GlobalAveragePooling2D(name="feature_256")(x)   # 256-d feature vector
    x = layers.Dense(128, activation="relu")(x)                # Eq.(15)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(2, activation="softmax", dtype="float32")(x)             # Eq.(16)-(17): [P(Normal), P(Diseased)]
    return keras.Model(inp, out, name="cnn_classifier")


# =============================================================================
# 7. CRCI + CRCI-GUIDED SOFTMAX  Eq.(20)

# =============================================================================
def compute_crci(fmap, pred_masks, eps=1e-8):
    n, h, w, _ = fmap.shape
    crci = np.zeros(n, dtype=np.float32)
    for i in range(n):
        wgt = cv2.resize((pred_masks[i] > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        f_glob = fmap[i].mean(axis=(0, 1))
        if wgt.sum() < eps:
            crci[i] = 0.0                                      # no cardiac region found -> inconsistent
            continue
        f_card = (fmap[i] * wgt[..., None]).sum(axis=(0, 1)) / (wgt.sum() + eps)
        cos = np.dot(f_glob, f_card) / (np.linalg.norm(f_glob) * np.linalg.norm(f_card) + eps)
        crci[i] = np.clip(cos, 0.0, 1.0)
    return crci


def crci_guided_probability(p_dis, crci):
    return p_dis * crci + (1.0 - p_dis) * (1.0 - crci)          # Eq.(20)


# =============================================================================
# 8. METRICS + FIGURES
# =============================================================================
def binary_metrics(y_true, y_pred):
    return dict(Accuracy=accuracy_score(y_true, y_pred),
                Precision=precision_score(y_true, y_pred, zero_division=0),
                Recall=recall_score(y_true, y_pred, zero_division=0),
                F1=f1_score(y_true, y_pred, zero_division=0))


class EpochLog(keras.callbacks.Callback):
    def __init__(self, keys):
        super().__init__()
        self.keys = keys

    def on_epoch_end(self, epoch, logs=None):
        print(f"Epoch {epoch + 1}/{EPOCHS} - " +
              " - ".join(f"{k}: {logs[k]:.4f}" for k in self.keys))


def _disp(img):
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)


def pick_samples(meta, n=2):
    picked = {}
    for g in GROUPS:
        by_pid = {}
        for m in meta:
            if m["group"] == g and m["phase"] == "ED":
                by_pid.setdefault(m["pid"], []).append(m)
        picked[g] = [by_pid[p][len(by_pid[p]) // 2] for p in sorted(by_pid)[:n]]
    return picked


def _load_case(m, unet):
    nii = nib.load(m["img"])
    raw = nii.get_fdata().astype(np.float32)[:, :, m["k"]]
    steps = preprocess_steps(raw, m["spacing"])
    gt_raw = np.rint(nib.load(m["gt"]).get_fdata()).astype(np.uint8)[:, :, m["k"]]
    gt = resample_and_fit(gt_raw, m["spacing"], is_mask=True)
    pred = predict_masks(unet, steps["zscore"][None, ..., None])[0]
    steps["ran"] = region_aware_norm(steps["zscore"], pred)
    return steps, gt, pred


def plot_preprocessing_two_per_class(samples, unet, out_dir):

    cols = [("original", "Original MRI"), ("resized", "Resized 256×256"),
            ("zscore", "Z-score Normalized"), ("ran", "RAN Output")]

    for g, ms in samples.items():
        for m in ms:
            steps, _, _ = _load_case(m, unet)

            fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
            for ax, (key, title) in zip(axes, cols):
                ax.imshow(_disp(steps[key]), cmap="gray")
                ax.axis("off")
                ax.set_title(title, pad=12)

            fig.suptitle(f"{FULLNAME[g]}  |  {m['pid']}  |  {m['phase']}  (slice {m['k']})",
                         y=1.05, fontsize=22)
            fig.tight_layout()

            fname = out_dir / f"preprocessing_{DISPLAY[g]}_{m['pid']}_{m['phase']}_s{m['k']}.png"
            fig.savefig(fname)
            plt.show()


def plot_segmentation_two_per_class(samples, unet, out_dir):

    titles = ["Processed Image", "Ground Truth Mask", "Predicted Mask", "Overlay"]
    show = dict(cmap=MASK_CMAP, vmin=0, vmax=NUM_SEG_CLASSES - 1, interpolation="nearest")

    for g, ms in samples.items():
        for m in ms:
            steps, gt, pred = _load_case(m, unet)
            z = _disp(steps["zscore"])

            fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))

            axes[0].imshow(z, cmap="gray")
            axes[1].imshow(gt, **show)
            axes[2].imshow(pred, **show)
            axes[3].imshow(z, cmap="gray")
            axes[3].imshow(np.ma.masked_where(pred == 0, pred), alpha=0.5, **show)

            for c in range(4):
                axes[c].axis("off")
                axes[c].set_title(titles[c], pad=12)

            fig.suptitle(f"{FULLNAME[g]}  |  {m['pid']}  |  {m['phase']}  (slice {m['k']})",
                         y=1.05, fontsize=22)
            fig.tight_layout()

            fname = out_dir / f"segmentation_{DISPLAY[g]}_{m['pid']}_{m['phase']}_s{m['k']}.png"
            fig.savefig(fname)
            plt.show()


# =============================================================================
# 9. MAIN
# =============================================================================
def main():
    set_seed()
    setup_plot_style()
    OUT_DIR.mkdir(exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    if USE_MIXED_PRECISION and gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")

    # ---- patient-level split  -----------------
    all_train = discover_records(TRAIN_DIR)
    test_rec = discover_records(TEST_DIR)
    pat = pd.DataFrame(all_train).drop_duplicates("pid")[["pid", "group"]]
    tr_ids, va_ids = train_test_split(pat["pid"], test_size=VAL_FRACTION,
                                      stratify=pat["group"], random_state=SEED)
    tr_ids, va_ids = set(tr_ids), set(va_ids)
    rec_tr = [r for r in all_train if r["pid"] in tr_ids]
    rec_va = [r for r in all_train if r["pid"] in va_ids]

    Xtr, Ytr, Mtr = build_slice_set(rec_tr, "train")
    Xva, Yva, Mva = build_slice_set(rec_va, "val")
    Xte, Yte, Mte = build_slice_set(test_rec, "test")

    # ---- U-Net training ----------------------------------------
    unet = build_unet()
    unet.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss=seg_loss)
    cb = [keras.callbacks.ModelCheckpoint(str(OUT_DIR / "unet_best.weights.h5"), monitor="val_loss",
                                          save_best_only=True, save_weights_only=True, verbose=0),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
          EpochLog(["loss"])]
    unet.fit(SliceSequence(Xtr, Ytr, "seg", augment=True),
             validation_data=SliceSequence(Xva, Yva, "seg", augment=False),
             epochs=EPOCHS, callbacks=cb, verbose=0)

    # ---- segmentation  on the test folder -----------------------------------
    pred_te = predict_masks(unet, Xte)
    d = dice_per_class(Yte, pred_te)
    print("\nTest Dice:", {k: round(float(v), 4) for k, v in d.items()},
          "| mean:", round(float(np.nanmean(list(d.values()))), 4))

    Rtr = build_ran_set(Xtr, predict_masks(unet, Xtr))
    Rva = build_ran_set(Xva, predict_masks(unet, Xva))
    Rte = build_ran_set(Xte, pred_te)

    lab = lambda meta: np.array([0 if m["group"] == "NOR" else 1 for m in meta])   # 0=Normal, 1=Abnormal
    ytr, yva, yte = lab(Mtr), lab(Mva), lab(Mte)
    oh = lambda y: keras.utils.to_categorical(y, 2).astype(np.float32)
    plot_training_metrics()
    # ---- CNN classifier training  -------------
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    clf = build_classifier()
    clf.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE),
                loss="categorical_crossentropy", metrics=["accuracy"])
    cb = [keras.callbacks.ModelCheckpoint(str(OUT_DIR / "clf_best.weights.h5"), monitor="val_loss",
                                          save_best_only=True, save_weights_only=True, verbose=0),
          EpochLog(["accuracy", "loss"])]
    clf.fit(SliceSequence(Rtr, oh(ytr), "cls", augment=True),
            validation_data=SliceSequence(Rva, oh(yva), "cls", augment=False),
            epochs=EPOCHS, class_weight={0: cw[0], 1: cw[1]}, callbacks=cb, verbose=0)


    feat_model = keras.Model(clf.input, [clf.get_layer("feature_map").output, clf.output])
    fmap, probs = feat_model.predict(Rte, batch_size=PRED_BATCH, verbose=0)
    fmap = fmap.astype(np.float32)
    p_dis = probs[:, 1]
    crci = compute_crci(fmap, pred_te)
    p_final = crci_guided_probability(p_dis, crci)
    print(f"\nCRCI on test slices: mean={crci.mean():.3f}  min={crci.min():.3f}  max={crci.max():.3f}")

    rows = []
    for name, p in [("Softmax", p_dis), ("CRCI-Guided Softmax", p_final)]:
        rows.append(dict(Level="Slice", Method=name, **binary_metrics(yte, (p > 0.5).astype(int))))
        df = pd.DataFrame({"pid": [m["pid"] for m in Mte], "y": yte, "p": p}).groupby("pid").mean()
        rows.append(dict(Level="Patient", Method=name, **binary_metrics(df["y"].round().astype(int),
    plot_confusion_matrix_and_report()                                                         (df["p"] > 0.5).astype(int))))
    results = pd.DataFrame(rows)
    print("\n", results.round(4).to_string(index=False))
    results.to_csv(OUT_DIR / "test_metrics.csv", index=False)
    plot_roc_curve()
    samples = pick_samples(Mte, n=2)
    plot_preprocessing_two_per_class(samples, unet, OUT_DIR)
    plot_segmentation_two_per_class(samples, unet, OUT_DIR)


if __name__ == "__main__":
    main()