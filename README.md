# MyPCD: Segmentasi Area Banjir

Aplikasi Streamlit untuk menandai area banjir pada foto udara dengan **threshold Otsu**. Unggah gambar, jalankan segmentasi, lalu lihat prediksi, overlay, dan skornya.

Aplikasi ini untuk belajar pengolahan citra, bukan untuk keputusan tanggap bencana.

## Cara memakai

1. Isi **Nama dataset** di panel kiri, lalu unggah foto udara area banjir milik Anda sendiri di bagian **Gambar** (JPG, PNG, BMP, atau TIF).
2. Jika punya, unggah juga **mask ground truth**: gambar hitam-putih dengan area banjir berwarna putih. Tanpa mask, skornya N/A.
3. Klik **Jalankan Segmentasi**, lalu buka tab **Hasil** dan **Evaluasi**.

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

## Pasang di Streamlit Community Cloud

1. Push repo ini ke GitHub.
2. Di Community Cloud, buat aplikasi baru dari repo tersebut.
3. Isi **Main file path** dengan `streamlit_app.py`.
4. Di **Advanced settings**, pilih **Python 3.11**.

Aplikasi tidak memerlukan secrets.

## Skor

Skor hanya dihitung jika ada mask ground truth dengan nama yang sama, misalnya `1.jpg` dan `1.png`. Tanpa mask, skornya **N/A**. Rumusnya ada di `processing/metrics.py`.

| Skor | Rumus |
|---|---|
| IoU | irisan / gabungan |
| Dice | 2 × irisan / (luas prediksi + luas mask) |
| Akurasi | piksel yang sama / semua piksel |

Otsu hanya melihat kecerahan. Atap, jalan, atau langit yang terang bisa ikut ditandai, sedangkan air yang gelap bisa terlewat. Kode juga mendukung U-Net, tetapi modelnya tidak disertakan.
