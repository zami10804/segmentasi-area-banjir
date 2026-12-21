# MyPCD: Segmentasi Area Banjir

Aplikasi Streamlit untuk menandai area banjir pada foto udara dengan **threshold Otsu**. Unggah gambar, jalankan segmentasi, lalu lihat prediksi, overlay, dan skornya.

**Buka aplikasi: https://segmentasi-area-banjir.streamlit.app/**

Aplikasi ini untuk belajar pengolahan citra, bukan untuk keputusan tanggap bencana.

## Cara memakai

1. Buka [aplikasinya](https://segmentasi-area-banjir.streamlit.app/).
2. Isi **Nama dataset** di panel kiri, lalu unggah foto udara area banjir milik Anda sendiri di bagian **Gambar** (JPG, PNG, BMP, atau TIF).
3. Jika punya, unggah juga **mask ground truth**: gambar hitam-putih dengan area banjir berwarna putih. Tanpa mask, skornya N/A.
4. Klik **Jalankan Segmentasi**, lalu buka tab **Hasil** dan **Evaluasi**.

Jika istilah di layar tampak aneh, misalnya "Dice" menjadi "Dadu", matikan terjemahan otomatis di browser.

## Cara kerja

1. Gambar diubah menjadi 512×512, dijadikan grayscale, lalu sedikit dihaluskan.
2. Metode Otsu mencari satu batas kecerahan yang paling baik memisahkan piksel gelap dan terang.
3. Piksel yang lebih terang dari batas itu ditandai sebagai banjir.

Kode juga mendukung U-Net, tetapi modelnya tidak disertakan. Metode yang benar-benar dipakai selalu ditulis di tab **Hasil**.

## Skor

Skor hanya dihitung jika ada mask ground truth dengan nama yang sama, misalnya `1.jpg` dan `1.png`. Tanpa mask, skornya **N/A** dan tidak ikut rata-rata. Rumusnya ada di `processing/metrics.py`.

| Skor | Rumus |
|---|---|
| IoU | irisan / gabungan |
| Dice | 2 × irisan / (luas prediksi + luas mask) |
| Akurasi | piksel yang sama / semua piksel |

### Hasil evaluasi

Rata-rata pada 290 pasang gambar dan mask dari dataset [Flood Area Segmentation](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation) di Kaggle:

| Metode | IoU | Dice | Akurasi |
|---|---|---|---|
| **Otsu** | **0,5182** | **0,6465** | **0,7215** |
| Pembanding: menebak semua piksel banjir | 0,4069 | 0,5516 | 0,4069 |

Dua pasang mask di dataset itu (`14`/`15` dan `2052`/`2053`) diduga tertukar. Skor di atas memakai dataset apa adanya. Gambar dataset tidak disertakan di repo ini karena hak pakai sebagian fotonya tidak jelas.

### Keterbatasan

- Otsu hanya melihat kecerahan. Atap, jalan, atau langit yang terang bisa ikut ditandai, sedangkan air yang gelap bisa terlewat.
- Otsu selalu membagi gambar menjadi gelap dan terang, sehingga foto tanpa banjir pun bisa ditandai.

## Data pengunjung

**Jangan unggah foto pribadi atau rahasia.** Data tidak disimpan permanen:

- Tiap sesi punya folder sementara sendiri dengan nama acak, sehingga pengunjung lain tidak bisa melihatnya.
- Folder dihapus saat sesi berakhir. Folder yang tertinggal dihapus setelah 60 menit tidak aktif, yaitu ketika ada sesi baru dibuka.
- Tombol **Hapus data saya** langsung menghapus semua unggahan dan hasil sesi itu.

| Batas per sesi | Nilai |
|---|---|
| Gambar | 20 |
| Mask | 20 |
| Total unggahan | 50 MB |
| Resolusi tiap gambar | 25 megapiksel |

Batasnya diatur di `processing/datasets.py`. Total ukuran baru diperiksa setelah file terkirim ke server.

## Jalankan di komputer sendiri (Windows)

Butuh Python 3.11. Dari folder proyek:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Buka http://127.0.0.1:8501. Tanpa `--server.address`, aplikasi bisa dibuka dari komputer lain di jaringan yang sama.

Jalankan tes dengan:

```powershell
.venv\Scripts\python -m unittest discover
```

## Struktur proyek

| Path | Isi |
|---|---|
| `streamlit_app.py` | Tampilan aplikasi |
| `processing/pipeline.py` | Proses segmentasi |
| `processing/metrics.py` | Rumus IoU, Dice, dan akurasi |
| `processing/datasets.py` | Unggahan, validasi, dan batas ukuran |
| `processing/sessions.py` | Folder sementara tiap sesi |
| `tests/` | Tes otomatis |
