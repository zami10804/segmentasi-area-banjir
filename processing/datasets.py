"""Logika unggahan, proses, dan hasil. Semua folder milik satu sesi pengunjung."""
import io
import json
import os
import shutil
import tempfile
import threading
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from werkzeug.utils import secure_filename

from processing.metrics import evaluate
from processing.pipeline import (
    IMAGE_EXTS, METRICS, df_to_histogram, df_to_lineplot, df_to_violin,
    list_files, pair_masks, run_pipeline, variant_filename,
)

# Batas untuk seluruh unggahan satu sesi
MAX_UPLOAD_MB = 50
MAX_FILES = 20  # berlaku untuk gambar, dan terpisah untuk mask
# Batas per gambar, diperiksa dari header sebelum gambarnya dibuka penuh
MAX_MEGAPIXELS = 25
# Banyak foto dari internet berekstensi .jpg padahal isinya WebP atau GIF
IMAGE_FORMATS = ["PNG", "JPEG", "BMP", "TIFF", "WEBP", "GIF"]

CHARTS = {"histogram": df_to_histogram, "line": df_to_lineplot, "violin": df_to_violin}
CHART_LOCK = threading.Lock()  # pyplot tidak aman dipakai beberapa thread sekaligus


class InvalidNameError(ValueError):
    """Nama dataset bukan satu komponen path biasa."""


# ---------------- Nama dan folder ----------------
def is_safe_name(name):
    """Nama dataset/file harus satu komponen path biasa, bukan path."""
    return (
        isinstance(name, str)
        and name.strip(" .") != ""
        and name == name.rstrip(" .")
        and not any(c in '/\\:*?"<>|' or ord(c) < 32 for c in name)
    )


def dataset_path(root, name):
    """Gabungkan path dengan aman; tolak jika keluar dari root."""
    if is_safe_name(name):
        path = os.path.join(root, name)
        if os.path.dirname(os.path.realpath(path)) == os.path.realpath(root):
            return path
    raise InvalidNameError("Nama dataset tidak valid")


def list_folders(root):
    if not os.path.exists(root):
        return []
    return [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]


def image_folder(dataset_base):
    """Folder gambar dataset. Unggahan lama menyimpan gambar langsung di root dataset."""
    sub = os.path.join(dataset_base, "images")
    if not os.path.isdir(sub) and list_files(dataset_base, IMAGE_EXTS):
        return dataset_base
    return sub


def count_images(dataset_base):
    return len(list_files(image_folder(dataset_base), IMAGE_EXTS))


# ---------------- Unggahan ----------------
def image_problem(data):
    """Alasan file ditolak, atau None jika isinya gambar yang boleh diproses."""
    unreadable = "isinya bukan gambar yang bisa dibaca"
    try:
        with Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as image:
            width, height = image.size
    except Exception:  # Pillow memakai banyak jenis error untuk file rusak
        return unreadable
    if width * height > MAX_MEGAPIXELS * 1_000_000:
        return f"resolusi {width}x{height} melebihi {MAX_MEGAPIXELS} megapiksel"
    try:
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            return unreadable
    except cv2.error:
        return unreadable
    return None


def limit_problem(upload_root, image_sizes, mask_sizes):
    """Pesan jika unggahan baru membuat sesi melewati batas, atau None."""
    counts = {"images": len(image_sizes), "masks": len(mask_sizes)}
    total = sum(image_sizes) + sum(mask_sizes)
    for name in list_folders(upload_root):
        for kind in counts:
            folder = os.path.join(upload_root, name, kind)
            files = list_files(folder, IMAGE_EXTS)
            counts[kind] += len(files)
            total += sum(os.path.getsize(os.path.join(folder, f)) for f in files)
    advice = "Kurangi file, atau klik “Hapus data saya” jika sudah pernah mengunggah."
    if counts["images"] > MAX_FILES or counts["masks"] > MAX_FILES:
        return f"Batasnya {MAX_FILES} gambar dan {MAX_FILES} mask per sesi. {advice}"
    if total > MAX_UPLOAD_MB * 1024 * 1024:
        return f"Batas total unggahan {MAX_UPLOAD_MB} MB per sesi. {advice}"
    return None


def save_files(files, folder):
    """
    Simpan gambar dari pasangan (nama, fungsi pembaca isi).
    File yang namanya sudah ada tidak ditimpa.
    """
    saved, skipped = 0, []
    for original_name, read in files:
        filename = secure_filename(original_name)
        target = os.path.join(folder, filename)
        if os.path.splitext(filename)[1].lower() not in IMAGE_EXTS:
            skipped.append(f"{original_name} (nama atau format tidak didukung)")
            continue
        if os.path.exists(target):
            skipped.append(f"{original_name} (nama ganda atau sudah ada)")
            continue
        data = read()
        problem = image_problem(data)
        if problem:
            skipped.append(f"{original_name} ({problem})")
            continue
        os.makedirs(folder, exist_ok=True)
        with open(target, "wb") as f:
            f.write(data)
        saved += 1
    return saved, skipped


def store_upload(upload_root, raw_name, images, masks):
    """Simpan unggahan dan kembalikan laporan. Laporan berisi "error" jika gagal."""
    dataset_name = secure_filename(raw_name.strip())
    if not dataset_name:
        return {"error": "Nama dataset kosong atau tidak valid. Gunakan huruf Latin atau angka."}

    base_path = dataset_path(upload_root, dataset_name)
    if not images and not (masks and os.path.isdir(base_path)):
        return {"error": "Pilih gambar. Mask saja hanya bisa ditambahkan ke dataset yang sudah ada."}

    images_path = image_folder(base_path)
    masks_path = os.path.join(base_path, "masks")
    saved_images, skipped = save_files(images, images_path)
    if not os.path.isdir(base_path):
        return {"error": "Tidak ada gambar yang valid, jadi dataset tidak dibuat.", "skipped": skipped}
    saved_masks, skipped_masks = save_files(masks, masks_path)

    mask_names = list_files(masks_path, IMAGE_EXTS)
    return {
        "dataset": dataset_name,
        "images": saved_images,
        "masks": saved_masks,
        "skipped": skipped + skipped_masks,
        "has_masks": bool(mask_names),
        "pairing": pair_masks(list_files(images_path, IMAGE_EXTS), mask_names),
    }


# ---------------- Proses ----------------
def _rename(source, target):
    """Windows menolak rename selama ada file yang sedang dibaca, jadi coba beberapa kali."""
    for attempt in range(10):
        try:
            return os.rename(source, target)
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def process_dataset(upload_root, results_root, name, on_progress=None):
    """
    Jalankan pipeline di folder sementara, lalu pasang hasilnya setelah lengkap.
    Jika terhenti di tengah, hasil sebelumnya tetap utuh dan hasil sebagian dibuang.
    """
    dataset_base = dataset_path(upload_root, name)
    final = dataset_path(results_root, name)
    work_root = os.path.abspath(results_root) + "_proses"
    os.makedirs(work_root, exist_ok=True)
    for old in list_folders(work_root):  # sisa proses yang dimatikan paksa
        path = os.path.join(work_root, old)
        if time.time() - os.path.getmtime(path) > 24 * 3600:
            shutil.rmtree(path, ignore_errors=True)

    work = tempfile.mkdtemp(dir=work_root)
    try:
        new, previous = os.path.join(work, "baru"), os.path.join(work, "lama")
        _, info = run_pipeline(
            image_dir=image_folder(dataset_base),
            mask_dir=os.path.join(dataset_base, "masks"),
            output_dir=new,
            on_progress=on_progress,
        )
        os.makedirs(results_root, exist_ok=True)
        if os.path.exists(final):
            _rename(final, previous)
        try:
            _rename(new, final)
        except OSError:
            if os.path.exists(previous):
                _rename(previous, final)
            raise
        return info
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            os.rmdir(work_root)
        except OSError:
            pass  # masih dipakai proses lain


# ---------------- Hasil ----------------
def load_results(results_root, name):
    """Kembalikan (dataframe, info), atau (None, {}) jika belum ada hasil."""
    base = dataset_path(results_root, name)
    csv_path = os.path.join(base, "results.csv")
    if not os.path.exists(csv_path):
        return None, {}
    df = pd.read_csv(csv_path, dtype={"Image": str, "Method": str, "Note": str})
    df[["Method", "Note"]] = df[["Method", "Note"]].fillna("")
    with open(os.path.join(base, "info.json"), encoding="utf-8") as f:
        return df, json.load(f)


def find_variant(root, name, variant, image, has_score):
    """
    Path gambar hasil, atau None jika tidak ada.
    ground_truth hanya dikembalikan jika dipakai pada proses terakhir.
    """
    if not is_safe_name(image) or (variant == "ground_truth" and not has_score):
        return None
    path = os.path.join(dataset_path(root, name), "images", variant, variant_filename(variant, image))
    return path if os.path.exists(path) else None


def make_chart(df, metric, chart_type, indonesian=False):
    """Grafik hanya dari gambar yang punya skor. None jika tidak ada."""
    scored = df.dropna(subset=METRICS)
    if scored.empty or chart_type not in CHARTS:
        return None
    with CHART_LOCK:
        return CHARTS[chart_type](scored, metric, indonesian)


def flood_baseline(results_root, name, df):
    """
    Rata-rata skor jika semua piksel ditebak banjir, hanya untuk gambar yang dinilai.
    Dihitung dari mask ground truth biner yang disimpan proses terakhir.
    None jika tidak ada skor atau ada file mask yang tidak bisa dibaca.
    """
    folder = os.path.join(dataset_path(results_root, name), "images", "ground_truth")
    scores = []
    for image in df.dropna(subset=METRICS)["Image"]:
        gt = cv2.imread(os.path.join(folder, variant_filename("ground_truth", image)), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            return None
        scores.append(evaluate(np.ones_like(gt), gt))
    return pd.DataFrame(scores)[METRICS].mean().to_dict() if scores else None
