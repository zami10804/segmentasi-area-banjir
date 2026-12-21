import io
import os
import struct
import tempfile
import time
import tomllib
import unittest
import zlib
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from processing import datasets, pipeline, sessions

PROJECT = Path(__file__).resolve().parent.parent

# Skor gambar sintetis dari synthetic_pair(), dihitung dengan versi lokal aplikasi
LOCAL_SCORES = {
    1: (0.6226517447551211, 0.7674496351638129, 0.8779373168945312),
    2: (0.622644401990613, 0.7674440576466056, 0.8779335021972656),
    3: (0.622644401990613, 0.7674440576466056, 0.8779335021972656),
}


def png(array):
    return cv2.imencode(".png", array)[1].tobytes()


def photo(size=512):
    """Separuh atas terang, sehingga hasil Otsu bisa diketahui."""
    image = np.zeros((size, size, 3), np.uint8)
    image[: size // 2] = 220
    return png(image)


def mask(rows=256):
    array = np.zeros((512, 512), np.uint8)
    array[:rows] = 255
    return png(array)


def synthetic_pair(seed):
    """Gambar berderau dan mask yang tumpang tindih sebagian, selalu sama untuk seed yang sama."""
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 120, (512, 512, 3), dtype=np.uint8)
    top, left = (int(v) for v in rng.integers(40, 200, 2))
    image[top:top + 250, left:left + 280] += 100
    truth = np.zeros((512, 512), np.uint8)
    truth[top + 30:top + 290, left - 20:left + 240] = 255
    return png(image), png(truth)


def header_only_png(width, height):
    """PNG yang headernya mengaku beresolusi sangat besar."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


class AppTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.patch(sessions, "ROOT", str(self.tmp / "sesi"))

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def open(self):
        at = AppTest.from_file(str(PROJECT / "streamlit_app.py"), default_timeout=60).run()
        self.assertFalse(at.exception)
        return at

    def folder(self, at):
        return Path(at.session_state["folder"])

    def click(self, at, key="run"):
        at.button(key=key).click().run()
        self.assertFalse(at.exception)
        return at

    def upload(self, at, name, images, masks=()):
        if at.radio(key="mode").value != "Unggah baru":
            at.radio(key="mode").set_value("Unggah baru").run()
        at.text_input(key="new_name").set_value(name)
        at.file_uploader[0].set_value([(n, d, "image/png") for n, d in images])
        at.file_uploader[1].set_value([(n, d, "image/png") for n, d in masks])
        return self.click(at)

    def text(self, at):
        kinds = ("markdown", "warning", "error", "info", "success", "subheader", "text")
        labels = [e.label for e in at.expander]
        return "\n".join([str(e.value) for kind in kinds for e in getattr(at, kind)] + labels)

    def metrics(self, at):
        return {m.label: m.value for m in at.metric}


class SessionTest(AppTestCase):
    def test_two_sessions_cannot_see_each_other(self):
        first, second = self.open(), self.open()
        self.assertNotEqual(self.folder(first), self.folder(second))
        self.upload(first, "rahasia_a", [("a.png", photo())], [("a.png", mask(256))])
        self.upload(second, "rahasia_b", [("b.png", photo())])

        for at, own, other in ((first, "rahasia_a", "rahasia_b"), (second, "rahasia_b", "rahasia_a")):
            at.run()
            self.assertEqual([o.split(" ")[0] for o in at.selectbox(key="dataset").options], [own])
            self.assertNotIn(other, self.text(at))
            files = [str(p) for p in self.folder(at).rglob("*")]
            self.assertTrue(any(own in f for f in files))
            self.assertFalse(any(other in f for f in files))
        self.assertEqual(self.metrics(first)["Gambar dinilai"], "1 dari 1")
        self.assertEqual(self.metrics(second)["Gambar dinilai"], "0 dari 1")
        self.assertEqual(self.open().radio(key="mode").options, ["Unggah baru"])

    def test_same_dataset_name_in_two_sessions(self):
        first, second = self.open(), self.open()
        self.upload(first, "uji", [("1.png", photo())], [("1.png", mask(256))])
        self.upload(second, "uji", [("1.png", photo())], [("1.png", mask(64))])
        self.assertNotEqual(self.metrics(first.run())["Rata-rata IoU"], self.metrics(second)["Rata-rata IoU"])

    def test_deleting_data_only_affects_own_session(self):
        first, second = self.open(), self.open()
        for at in (first, second):
            self.upload(at, "uji", [("1.png", photo())])
        old = self.folder(first)
        self.click(first, "delete")
        self.assertFalse(old.exists())
        self.assertIn("sudah dihapus", self.text(first))
        self.assertIn("Mulai dalam 3 langkah", self.text(first))
        self.assertIn("uji", second.run().selectbox(key="dataset").value)

    def test_only_inactive_sessions_are_cleaned(self):
        old, active = Path(sessions.create()), Path(sessions.create())
        unrelated = Path(sessions.ROOT) / "bukan_sesi"
        unrelated.mkdir()
        expired = time.time() - sessions.TTL_SECONDS - 60
        for folder in (old, unrelated):
            os.utime(folder, (expired, expired))
        sessions.create()
        self.assertFalse(old.exists())
        self.assertTrue(active.exists())
        self.assertTrue(unrelated.exists())

    def test_expired_session_gets_new_folder_and_message(self):
        at = self.open()
        self.upload(at, "uji", [("1.png", photo())])
        old = self.folder(at)
        sessions.delete(str(old))
        at.run()
        self.assertFalse(at.exception)
        self.assertNotEqual(self.folder(at), old)
        self.assertIn("lama tidak aktif", self.text(at))

    def test_nothing_is_written_to_the_project_folder(self):
        before = {p for p in PROJECT.rglob("*") if "__pycache__" not in p.parts}
        self.upload(self.open(), "uji", [("1.png", photo())])
        self.assertEqual(before, {p for p in PROJECT.rglob("*") if "__pycache__" not in p.parts})


class LimitTest(AppTestCase):
    def uploads(self, at):
        return sorted(p.name for p in (self.folder(at) / "uploads").iterdir())

    def test_configured_limits(self):
        self.assertEqual((datasets.MAX_UPLOAD_MB, datasets.MAX_FILES), (50, 20))
        config = tomllib.loads((PROJECT / ".streamlit/config.toml").read_text(encoding="utf-8"))
        self.assertEqual(config["server"], {"maxUploadSize": 50})

    def test_twenty_images_are_accepted_and_twenty_one_rejected(self):
        small = photo(16)
        at = self.upload(self.open(), "uji", [(f"{i}.png", small) for i in range(21)])
        self.assertIn("Batasnya 20 gambar", self.text(at))
        self.assertEqual(self.uploads(at), [])
        at = self.upload(self.open(), "uji", [(f"{i}.png", small) for i in range(20)])
        self.assertIn("20 gambar diproses", self.text(at))

    def test_image_limit_counts_earlier_uploads(self):
        small = photo(16)
        at = self.upload(self.open(), "satu", [(f"{i}.png", small) for i in range(15)])
        self.upload(at, "dua", [(f"{i}.png", small) for i in range(6)])
        self.assertIn("Batasnya 20 gambar", self.text(at))
        self.assertEqual(self.uploads(at), ["satu"])

    def test_total_size_limit(self):
        limit = 50 * 1024 * 1024
        root = self.tmp / "uploads"
        self.assertIsNone(datasets.limit_problem(str(root), [limit - 10], [10]))
        self.assertIn("50 MB", datasets.limit_problem(str(root), [limit - 10], [11]))
        (root / "uji/images").mkdir(parents=True)
        (root / "uji/images/1.png").write_bytes(b"x" * 100)
        self.assertIn("50 MB", datasets.limit_problem(str(root), [limit - 99], []))

    def test_total_size_limit_in_app(self):
        self.patch(datasets, "MAX_UPLOAD_MB", 0)
        at = self.upload(self.open(), "uji", [("1.png", photo())])
        self.assertIn("Batas total unggahan", self.text(at))
        self.assertEqual(self.uploads(at), [])

    def test_resolution_is_checked_before_decoding(self):
        bomb = header_only_png(12000, 12000)
        with mock.patch.object(datasets.cv2, "imdecode", side_effect=AssertionError("dibuka penuh")):
            self.assertIn("melebihi 25 megapiksel", datasets.image_problem(bomb))
        at = self.upload(self.open(), "uji", [("1.png", bomb)])
        self.assertIn("melebihi 25 megapiksel", self.text(at))
        self.assertEqual(self.uploads(at), [])
        self.assertIsNone(datasets.image_problem(png(np.zeros((5000, 5000), np.uint8))))
        self.assertIsNotNone(datasets.image_problem(png(np.zeros((5000, 5001), np.uint8))))

    def test_webp_and_gif_named_jpg_are_accepted(self):
        for kind in ("WEBP", "GIF"):
            with self.subTest(kind=kind):
                buffer = io.BytesIO()
                Image.new("RGB", (64, 64), "white").save(buffer, kind)
                self.assertIsNone(datasets.image_problem(buffer.getvalue()))

    def test_fake_images_and_dangerous_names_are_rejected(self):
        for data in (b"<script>", b"", b"GIF89a" + b"0" * 50):
            self.assertIsNotNone(datasets.image_problem(data))
        at = self.open()
        for name in ("../luar", "..\\luar", "..", ""):
            with self.subTest(name=name):
                self.upload(at, name, [("1.png", photo())])
                self.assertEqual(len(at.error), 1)
                self.assertEqual(self.uploads(at), [])


class ResultTest(AppTestCase):
    def test_privacy_warning_is_shown(self):
        text = self.text(self.open())
        self.assertIn("Jangan unggah foto pribadi", text)
        self.assertIn("tidak disimpan permanen", text)

    def test_without_mask_is_na(self):
        at = self.upload(self.open(), "uji", [("1.png", photo())])
        self.assertEqual({self.metrics(at)[k] for k in ("IoU", "Dice", "Akurasi", "Rata-rata IoU")}, {"N/A"})
        self.assertIn("Metode: **Otsu Threshold**", self.text(at))

    def test_error_details_are_not_shown(self):
        with mock.patch.object(datasets, "run_pipeline", side_effect=RuntimeError("C:/jalur/khusus")):
            at = self.upload(self.open(), "uji", [("1.png", photo())])
        self.assertIn("Proses gagal", self.text(at))
        self.assertNotIn("jalur", self.text(at))

    def test_scores_equal_local_version(self):
        pairs = {f"{seed}.png": synthetic_pair(seed) for seed in LOCAL_SCORES}
        at = self.upload(self.open(), "uji", [(n, p[0]) for n, p in pairs.items()],
                         [(n, p[1]) for n, p in pairs.items()])
        df, _ = datasets.load_results(str(self.folder(at) / "results"), "uji")
        self.assertEqual(len(df), 3)
        for seed, expected in LOCAL_SCORES.items():
            row = df.set_index("Image").loc[f"{seed}.png"]
            for metric, value in zip(pipeline.METRICS, expected):
                self.assertAlmostEqual(row[metric], value, places=9)

    def test_start_page_explains_uploading(self):
        at = self.open()
        self.assertEqual(at.radio(key="mode").options, ["Unggah baru"])
        for text in ("Unggah foto Anda sendiri", "Paling banyak 20 gambar", "tidak wajib"):
            self.assertIn(text, self.text(at))
        self.assertNotIn("contoh", self.text(at).lower())
        self.upload(at, "uji", [("1.png", photo())])
        self.assertNotIn("Unggah foto Anda sendiri", self.text(at))


class RequirementsTest(unittest.TestCase):
    def test_versions_are_pinned_and_opencv_is_headless(self):
        lines = (PROJECT / "requirements.txt").read_text(encoding="utf-8").split("\n")
        packages = [line for line in lines if line and not line.startswith("#")]
        for line in packages:
            self.assertRegex(line, r"^[A-Za-z0-9_.-]+==[0-9][0-9.]*$")
        opencv = [p for p in packages if p.startswith("opencv")]
        self.assertEqual([p.split("==")[0] for p in opencv], ["opencv-python-headless"])


if __name__ == "__main__":
    unittest.main()
