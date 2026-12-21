"""Folder sementara untuk tiap sesi pengunjung, agar datanya tidak saling terlihat."""
import os
import shutil
import tempfile
import time

ROOT = os.path.join(tempfile.gettempdir(), "mypcd_sesi")
PREFIX = "sesi_"
TTL_SECONDS = 60 * 60  # sesi yang tidak aktif selama ini dihapus


def create():
    """Buat folder sesi baru dengan nama acak yang hanya bisa dibuka pemilik proses."""
    cleanup()
    os.makedirs(ROOT, mode=0o700, exist_ok=True)
    folder = tempfile.mkdtemp(prefix=PREFIX, dir=ROOT)
    os.mkdir(os.path.join(folder, "uploads"))
    os.mkdir(os.path.join(folder, "results"))
    return folder


def touch(folder):
    """Tandai sesi masih aktif. Kembalikan False jika foldernya sudah dihapus."""
    try:
        os.utime(folder)
    except FileNotFoundError:
        return False
    return True


def delete(folder):
    shutil.rmtree(folder, ignore_errors=True)


def cleanup():
    """Hapus folder sesi yang lama tidak aktif."""
    if not os.path.isdir(ROOT):
        return
    for entry in os.scandir(ROOT):
        try:
            expired = time.time() - entry.stat().st_mtime > TTL_SECONDS
        except FileNotFoundError:
            continue  # sudah dihapus sesi lain
        if entry.name.startswith(PREFIX) and entry.is_dir(follow_symlinks=False) and expired:
            delete(entry.path)
