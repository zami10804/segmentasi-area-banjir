"""Satu-satunya sumber rumus skor segmentasi."""
import cv2
import numpy as np

# Mask 8-bit (0/255) dianggap banjir jika nilainya di atas titik tengah.
MASK_THRESHOLD = 127


def to_binary(mask):
    """Ubah mask menjadi 0/1. Menerima mask 0/1 (atau bool) maupun 0/255."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Mask harus 2 dimensi, bukan {mask.shape}")
    threshold = MASK_THRESHOLD if mask.size and mask.max() > 1 else 0
    return (mask > threshold).astype(np.uint8)


def is_ambiguous(mask):
    """True jika mask berisi nilai selain 0/1 tetapi tidak ada yang melewati ambang.

    Contohnya mask label kelas (0, 1, 2). Arti nilainya tidak bisa dipastikan.
    """
    return 1 < int(np.max(mask)) <= MASK_THRESHOLD


def _prepare(pred, gt):
    pred, gt = to_binary(pred), to_binary(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"Ukuran berbeda: {pred.shape} dan {gt.shape}")
    return pred, gt


def pixel_accuracy(pred, gt):
    pred, gt = _prepare(pred, gt)
    return float(np.mean(pred == gt))


def dice_score(pred, gt):
    pred, gt = _prepare(pred, gt)
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return 1.0  # keduanya kosong, berarti identik
    return 2 * int((pred & gt).sum()) / total


def iou_score(pred, gt):
    pred, gt = _prepare(pred, gt)
    union = int((pred | gt).sum())
    if union == 0:
        return 1.0  # keduanya kosong, berarti identik
    return int((pred & gt).sum()) / union


def evaluate(pred, gt):
    """Hitung semua skor. Mask disamakan ke ukuran prediksi (nearest-neighbor)."""
    pred, gt = to_binary(pred), to_binary(gt)
    if gt.shape != pred.shape:
        height, width = pred.shape
        gt = cv2.resize(gt, (width, height), interpolation=cv2.INTER_NEAREST)
    return {
        "IoU": iou_score(pred, gt),
        "Dice Score": dice_score(pred, gt),
        "Pixel Accuracy": pixel_accuracy(pred, gt),
    }
