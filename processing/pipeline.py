import os
import json
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg") # Backend non-interaktif agar tidak error di web
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import seaborn as sns
import io
import base64

from processing.metrics import evaluate, is_ambiguous, to_binary

# --- Konfigurasi ---
TARGET_SIZE = (512, 512)
MODEL_FILENAME = "unet_model.h5"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}
# Mask disimpan tanpa kompresi lossy agar nilainya tetap 0/255
MASK_VARIANTS = {"threshold", "prediction", "ground_truth"}

METHOD_UNET = "U-Net"
METHOD_OTSU = "Otsu Threshold"
METRICS = ["IoU", "Dice Score", "Pixel Accuracy"]
RESULT_COLUMNS = ["Image", *METRICS, "Method", "Note"]

# Path Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)

class NoImagesError(ValueError):
    """Tidak ada gambar yang bisa diproses."""


AI_MODEL = None
HAS_TF = False

# Coba Load TensorFlow & Model
try:
    from tensorflow.keras.models import load_model
    HAS_TF = True
except ImportError:
    print("[WARNING] TensorFlow not installed.")

def load_ai_model():
    """Load model sekali saja (Singleton). Mengembalikan (model, peringatan)."""
    global AI_MODEL
    if AI_MODEL is not None:
        return AI_MODEL, None
    if not os.path.exists(MODEL_PATH):
        return None, None
    if not HAS_TF:
        return None, f"{MODEL_FILENAME} ada, tetapi TensorFlow tidak terpasang. Memakai {METHOD_OTSU}."
    try:
        # compile=False mencegah error jika ada custom metric
        AI_MODEL = load_model(MODEL_PATH, compile=False)
        print(f"[SUCCESS] Model loaded: {MODEL_PATH}")
        return AI_MODEL, None
    except Exception as e:
        print(f"[ERROR] Failed loading model: {e}")
        return None, f"{MODEL_FILENAME} gagal dimuat. Memakai {METHOD_OTSU}."

# --- LOGIKA VARIANT GAMBAR (Sesuai Kode Anda) ---
def variant_filename(variant, image_name):
    """
    Nama file hasil: mask sebagai PNG, foto sebagai JPG, keduanya tampil di browser.
    Nama asli dipertahankan utuh agar 1.jpg dan 1.png tidak saling menimpa.
    """
    return image_name + (".png" if variant in MASK_VARIANTS else ".jpg")


def save_variants(img_rgb, gray, clahe_img, thresh_img, pred_mask, gt_mask, output_dir, filename):
    """
    Menyimpan variasi gambar ke folder terpisah untuk kebutuhan laporan.
    """
    def save(folder, img, is_gray=False):
        # Buat folder jika belum ada
        p = output_dir / "images" / folder
        p.mkdir(parents=True, exist_ok=True)
        save_path = p / variant_filename(folder, filename)

        if is_gray:
            cv2.imwrite(str(save_path), img)
        else:
            # Convert RGB -> BGR untuk OpenCV
            cv2.imwrite(str(save_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # 1. Simpan Preprocessing Variants
    save("original", img_rgb)
    save("grayscale", gray, is_gray=True)
    save("clahe", clahe_img, is_gray=True)
    save("threshold", thresh_img, is_gray=True) # Pembanding Konvensional

    # 2. Simpan Prediksi & Overlay
    pred_vis = (pred_mask * 255).astype(np.uint8)
    save("prediction", pred_vis, is_gray=True)

    if gt_mask is not None:
        save("ground_truth", gt_mask * 255, is_gray=True)

    # Overlay Merah
    overlay = img_rgb.copy()
    overlay[pred_mask == 1] = [255, 0, 0] # Warna Merah
    output_overlay = cv2.addWeighted(overlay, 0.4, img_rgb, 0.6, 0)
    save("overlay", output_overlay)


# --- PASANGAN GAMBAR DAN MASK ---
def list_files(folder, exts):
    if not folder or not Path(folder).is_dir():
        return []
    return sorted(p.name for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


def pair_masks(image_names, mask_names):
    """
    Pasangkan mask dengan gambar berdasarkan nama file tanpa ekstensi.
    Nama ganda tidak dipasangkan karena pasangan yang benar tidak bisa dipastikan.
    """
    images, masks = defaultdict(list), defaultdict(list)
    for name in image_names:
        images[Path(name).stem].append(name)
    for name in mask_names:
        masks[Path(name).stem].append(name)

    report = {"pairs": {}, "unpaired_images": [], "unpaired_masks": [],
              "duplicate_images": [], "duplicate_masks": []}
    for stem, names in images.items():
        if len(names) > 1:
            report["duplicate_images"] += names
        elif stem not in masks:
            report["unpaired_images"] += names
        elif len(masks[stem]) == 1:
            report["pairs"][names[0]] = masks[stem][0]
    for stem, names in masks.items():
        if len(names) > 1:
            report["duplicate_masks"] += names
        elif stem not in images:
            report["unpaired_masks"] += names
    return report


def load_ground_truth(name, pairing, mask_dir, image_shape):
    """Kembalikan (mask mentah atau None, catatan)."""
    if name in pairing["duplicate_images"]:
        return None, "Nama gambar ganda, mask tidak bisa dipasangkan"
    if name not in pairing["pairs"]:
        stem = Path(name).stem
        if any(Path(m).stem == stem for m in pairing["duplicate_masks"]):
            return None, "Nama mask ganda, tidak bisa dipasangkan"
        return None, "Tidak ada mask pasangan"

    gt = cv2.imread(str(Path(mask_dir) / pairing["pairs"][name]), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        return None, "File mask tidak bisa dibaca"
    if is_ambiguous(gt):
        return None, "Nilai mask tidak dikenali (harus 0/1 atau 0/255)"
    if gt.shape != image_shape:
        return gt, (f"Ukuran mask {gt.shape[1]}x{gt.shape[0]} berbeda dari gambar "
                    f"{image_shape[1]}x{image_shape[0]}; pastikan pasangannya benar")
    return gt, ""


# --- SEGMENTASI ---
def predict_mask(model, img_input, thresh_img):
    """Kembalikan (mask 0/1, metode yang benar-benar dipakai, peringatan)."""
    if model is None:
        return to_binary(thresh_img), METHOD_OTSU, ""
    try:
        batch = np.expand_dims(img_input.astype("float32") / 255.0, axis=0)
        pred = np.squeeze(model.predict(batch, verbose=0)[0])
        if pred.shape != thresh_img.shape:
            raise ValueError(f"Ukuran prediksi {pred.shape} tidak sesuai")
        return (pred > 0.5).astype(np.uint8), METHOD_UNET, ""
    except Exception as e:
        print(f"Pred Error: {e}")
        return to_binary(thresh_img), METHOD_OTSU, f"Prediksi U-Net gagal, memakai {METHOD_OTSU}"


# --- HELPER GRAFIK ---
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig) 
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def use_decimal_comma(ax):
    for axis in (ax.xaxis, ax.yaxis):
        if isinstance(axis.get_major_formatter(), ScalarFormatter):
            axis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))

def df_to_histogram(df, column, indonesian=False):
    fig, ax = plt.subplots(figsize=(8, 4))
    if column in df.columns:
        df[column].plot(kind="hist", bins=15, ax=ax, color='skyblue', edgecolor='black', title=f"Distribusi {column}")
    if indonesian:
        ax.set(xlabel=column, ylabel="Jumlah gambar")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        use_decimal_comma(ax)
    return fig_to_base64(fig)

def df_to_lineplot(df, column, indonesian=False):
    fig, ax = plt.subplots(figsize=(8, 4))
    if column in df.columns:
        df[column].plot(kind="line", marker='o', ax=ax, title=f"{column} per Image")
    if indonesian:
        ax.set(title=f"{column} per gambar", xlabel="Urutan gambar di tabel", ylabel=column)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        use_decimal_comma(ax)
    return fig_to_base64(fig)

def df_to_violin(df, column, indonesian=False):
    fig, ax = plt.subplots(figsize=(8, 6))
    if column in df.columns:
        sns.violinplot(y=df[column], ax=ax, color='lightgreen')
    if indonesian:
        ax.set_title(f"Sebaran {column}")
        use_decimal_comma(ax)
    return fig_to_base64(fig)


# --- PIPELINE UTAMA (Dipanggil App.py) ---
def run_pipeline(image_dir, mask_dir=None, output_dir=None, on_progress=None):
    """on_progress(selesai, total) dipanggil sebelum tiap gambar dan sekali di akhir."""
    image_dir = Path(image_dir)
    output_dir = Path(output_dir) if output_dir else None

    model, model_warning = load_ai_model()
    warnings = [model_warning] if model_warning else []

    image_names = list_files(image_dir, IMAGE_EXTS)
    pairing = pair_masks(image_names, list_files(mask_dir, IMAGE_EXTS))

    results = []
    unreadable = []
    print(f"Processing {len(image_names)} images...")

    for index, name in enumerate(image_names):
        if on_progress:
            on_progress(index, len(image_names))

        # A. Preprocessing Variasi (Untuk Laporan)
        original_bgr = cv2.imread(str(image_dir / name))
        if original_bgr is None:
            unreadable.append(name)
            continue

        # Resize ke 512x512
        img_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
        img_input = cv2.resize(img_rgb, TARGET_SIZE)

        # 1. Grayscale
        gray = cv2.cvtColor(img_input, cv2.COLOR_RGB2GRAY)
        # 2. CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gray)
        # 3. Threshold (Otsu)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # B. Segmentasi
        pred_mask, method, pred_warning = predict_mask(model, img_input, thresh_img)

        # C. Skor dari mask di memori. Tanpa mask, skor dibiarkan kosong (N/A).
        gt, gt_note = load_ground_truth(name, pairing, mask_dir, original_bgr.shape[:2])
        scores = dict.fromkeys(METRICS)
        gt_view = None
        if gt is not None:
            scores = evaluate(pred_mask, gt)
            gt_view = cv2.resize(to_binary(gt), TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

        note = "; ".join(n for n in (pred_warning, gt_note) if n)
        results.append({"Image": name, **scores, "Method": method, "Note": note})

        # D. Simpan Gambar ke Folder
        if output_dir:
            save_variants(img_input, gray, clahe_img, thresh_img, pred_mask, gt_view, output_dir, name)

    if on_progress:
        on_progress(len(image_names), len(image_names))

    if not results:
        raise NoImagesError(
            "Tidak ada gambar yang bisa diproses. Gunakan .png, .jpg, .jpeg, .bmp, atau .tif yang tidak rusak."
        )

    failed = sum("Prediksi U-Net gagal" in r["Note"] for r in results)
    if failed:
        warnings.append(f"Prediksi U-Net gagal pada {failed} gambar. Gambar itu memakai {METHOD_OTSU}.")

    df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    info = {
        "total": len(df),
        "scored": int(df["IoU"].notna().sum()),
        "methods": {k: int(v) for k, v in df["Method"].value_counts().items()},
        "warnings": warnings,
        "unreadable": unreadable,
        **{k: v for k, v in pairing.items() if k != "pairs"},
    }
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "results.csv", index=False)
        (output_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    return df, info
