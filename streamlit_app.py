"""Tampilan Streamlit untuk Community Cloud. Data tiap pengunjung ada di folder sesinya sendiri."""
import base64
import os

import pandas as pd
import streamlit as st

from processing import datasets, sessions
from processing.pipeline import IMAGE_EXTS, METRICS, NoImagesError

EXISTING, NEW = "Dataset yang ada", "Unggah baru"
FILE_TYPES = sorted(e.lstrip(".") for e in IMAGE_EXTS)
METRIC_LABELS = {"IoU": "IoU", "Dice Score": "Dice", "Pixel Accuracy": "Akurasi"}
CHART_LABELS = {"histogram": "Histogram", "line": "Garis", "violin": "Violin"}
VARIANTS = [("original", "Gambar asli"), ("ground_truth", "Ground truth"),
            ("prediction", "Prediksi"), ("overlay", "Overlay (merah = banjir)")]
PAIRING_LABELS = {
    "unpaired_images": "Gambar tanpa mask (skor N/A)",
    "unpaired_masks": "Mask tanpa gambar (diabaikan)",
    "duplicate_images": "Nama gambar ganda (skor N/A)",
    "duplicate_masks": "Nama mask ganda (diabaikan)",
    "unreadable": "Gambar tidak bisa dibaca (dilewati)",
}
MASK_HELP = "Nama file harus sama dengan gambarnya, misalnya 1.jpg dan 1.png."
# Jarak kosong bawaan Streamlit di bagian atas terlalu besar. Jika panel kiri tertutup atau layar
# sempit, sisakan 4rem agar judul tidak tertutup bilah atas.
COMPACT_TOP = """<style>
[data-testid="stMainBlockContainer"] { padding-top: 4rem; }
@media (min-width: 769px) {
  .stApp:has([data-testid="stSidebar"][data-collapsed="false"]) [data-testid="stMainBlockContainer"] { padding-top: 2rem; }
}
[data-testid="stMainBlockContainer"] h1 { padding-top: 0; }
[data-testid="stSidebarHeader"] { height: 2rem; margin-bottom: 0; padding-top: 0; padding-bottom: 0; }
</style>"""
state = st.session_state


def number(value, digits=4):
    """Angka untuk layar: koma desimal, atau N/A."""
    return "N/A" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def natural_key(name):
    return (0, int(name), "") if name.isdecimal() else (1, 0, name.lower())


# ---------------- Sesi ----------------
@st.cache_resource(scope="session", show_spinner=False, on_release=sessions.delete)
def delete_when_session_ends(folder):
    """Streamlit memanggil sessions.delete(folder) saat sesi pengunjung berakhir."""
    return folder


def prepare_session():
    """Siapkan folder sesi. Folder yang sudah dibersihkan diganti dengan yang baru."""
    folder = state.get("folder")
    if folder and sessions.touch(folder):
        return
    if folder:
        state.message = {"error": "Data sesi ini sudah dihapus karena lama tidak aktif. Silakan unggah lagi."}
    state.folder = delete_when_session_ends(sessions.create())


def uploads_root():
    return os.path.join(state.folder, "uploads")


def results_root():
    return os.path.join(state.folder, "results")


def delete_my_data():
    sessions.delete(state.folder)
    del state["folder"]
    state.baselines = {}
    state.upload_round = state.get("upload_round", 0) + 1
    state.message = {"success": "Semua unggahan dan hasil Anda sudah dihapus."}


# ---------------- Data ----------------
def list_datasets():
    """Dataset milik sesi ini: {nama: jumlah gambar}."""
    return {n: datasets.count_images(os.path.join(uploads_root(), n))
            for n in sorted(datasets.list_folders(uploads_root()), key=natural_key)}


def session_baseline(name, df):
    """Pembanding "semua banjir", disimpan di sesi agar tidak dihitung ulang tiap interaksi."""
    key = name, os.path.getmtime(os.path.join(results_root(), name, "results.csv"))
    baselines = state.setdefault("baselines", {})
    if key not in baselines:
        baselines[key] = datasets.flood_baseline(results_root(), name, df)
    return baselines[key]


# ---------------- Proses ----------------
def upload_key(kind):
    # Nomor berubah setelah berhasil, sehingga pilihan file dikosongkan
    return f"{kind}_{state.get('upload_round', 0)}"


def request_run():
    """
    Catat isi form saat tombol diklik. Tidak boleh dibaca belakangan, karena Streamlit
    membuang isian yang berubah bersamaan dengan saat kontrolnya dinonaktifkan.
    """
    is_new = state.mode == NEW
    state.job = {
        "is_new": is_new,
        "name": state.get("new_name", "") if is_new else state.dataset,
        "images": (state.get(upload_key("images")) or []) if is_new else [],
        "masks": state.get(upload_key("masks")) or [],
    }


def save_upload(name, images, masks):
    """Simpan unggahan. Kembalikan (laporan, pesan error atau None)."""
    if not datasets.is_safe_name(name.strip()):
        return {}, "Nama dataset kosong atau tidak valid. Gunakan huruf, angka, atau garis bawah."
    problem = datasets.limit_problem(uploads_root(), [f.size for f in images], [f.size for f in masks])
    if problem:
        return {}, problem
    report = datasets.store_upload(
        uploads_root(), name,
        [(f.name, f.getvalue) for f in images], [(f.name, f.getvalue) for f in masks],
    )
    return report, report.get("error")


def execute(job, progress_slot):
    """Simpan unggahan bila ada, lalu jalankan segmentasi dengan indikator kemajuan."""
    name, report = job["name"], {}
    if job["is_new"] or job["masks"]:
        progress_slot.progress(0.0, "Menyimpan file...")
        report, error = save_upload(name, job["images"], job["masks"])
        if error:
            return {"error": error, "skipped": report.get("skipped", [])}
        name = report["dataset"]

    # File sudah tersimpan, jadi dataset dipilih walaupun prosesnya nanti gagal
    state.goto = name
    state.upload_round = state.get("upload_round", 0) + 1

    def on_progress(done, total):
        progress_slot.progress(done / total if total else 1.0, f"Memproses {done} dari {total} gambar")

    result = {"skipped": report.get("skipped", [])}
    try:
        info = datasets.process_dataset(uploads_root(), results_root(), name, on_progress)
    except NoImagesError as e:
        return result | {"error": str(e)}
    except Exception as e:
        print(f"Error Pipeline: {e}")
        return result | {"error": "Proses gagal, hasil tidak disimpan. Coba lagi dengan gambar lain."}
    saved = f"{report['images']} gambar dan {report['masks']} mask disimpan. " if report else ""
    return result | {"success": f"{saved}{info['total']} gambar diproses, {info['scored']} punya skor."}


# ---------------- Tampilan ----------------
def show_guide(has_dataset):
    st.subheader("Mulai dalam 3 langkah")
    if has_dataset:
        first = "**Periksa dataset** yang terpilih di panel kiri. Tambahkan mask jika ingin melihat skor."
    else:
        first = ("**Unggah foto Anda sendiri** di panel kiri: isi **Nama dataset**, lalu klik **Upload** "
                 "di bagian **Gambar** dan pilih satu atau beberapa foto udara area banjir.")
    st.markdown(f"1. {first}\n"
                "2. **Klik “Jalankan Segmentasi”** dan tunggu sampai selesai.\n"
                "3. **Buka tab Hasil** untuk membandingkan gambar, lalu **tab Evaluasi** untuk melihat skor.")
    if not has_dataset:
        st.markdown(
            "**Tentang file yang diunggah**\n"
            f"- Format JPG, PNG, BMP, atau TIF. Paling banyak {datasets.MAX_FILES} gambar per sesi, "
            f"total {datasets.MAX_UPLOAD_MB} MB, dan {datasets.MAX_MEGAPIXELS} megapiksel per gambar.\n"
            "- **Mask ground truth** tidak wajib. Tanpa mask, area banjir tetap ditandai, tetapi skornya N/A.\n"
            "- Mask adalah gambar hitam-putih dengan area banjir berwarna putih. Nama filenya harus sama "
            "dengan fotonya, misalnya `1.jpg` dan `1.png`.\n"
            "- Di ponsel, panel kiri dibuka lewat tombol panah di kiri atas."
        )


def show_file_lists(lists):
    for label, names in lists:
        if names:
            with st.expander(f"{label}: {len(names)}"):
                st.text(", ".join(names))


def show_message(message):
    if message.get("error"):
        st.error(message["error"])
    if message.get("success"):
        st.success(message["success"])
    show_file_lists([("File dilewati", message.get("skipped"))])


def show_privacy_notice():
    st.warning("**Jangan unggah foto pribadi atau rahasia.** Aplikasi ini terbuka untuk umum. "
               "Data tidak disimpan permanen: unggahan dan hasil dihapus saat sesi berakhir "
               f"atau setelah sekitar {sessions.TTL_SECONDS // 60} menit tidak aktif, jadi unduh CSV yang Anda perlukan.")


def show_results(name, df, running):
    image = st.selectbox("Gambar", df["Image"].tolist(), key=f"image_{name}", disabled=running)
    row = df[df["Image"] == image].iloc[0]
    st.markdown(f"Metode: **{row['Method']}**")
    for column, metric in zip(st.columns(3), METRICS):
        column.metric(METRIC_LABELS[metric], number(row[metric]))
    if row["Note"]:
        st.info(row["Note"])

    has_score = not pd.isna(row["IoU"])
    for pair in (VARIANTS[:2], VARIANTS[2:]):
        for column, (variant, label) in zip(st.columns(2), pair):
            with column:
                st.markdown(f"**{label}**")
                path = datasets.find_variant(results_root(), name, variant, image, has_score)
                if path:
                    st.image(path, width="stretch")
                elif variant == "ground_truth":
                    st.info("Tidak ada mask yang bisa dipakai untuk gambar ini.")
                else:
                    st.warning("File gambar tidak ditemukan.")


def show_meaning(means, baseline, count):
    st.subheader("Apa arti skor ini?")
    st.markdown(
        f"Rata-rata dari **{count} gambar yang punya mask**. "
        "Semua skor bernilai 0 sampai 1; makin dekat ke 1 makin baik.\n"
        f"- **IoU {number(means['IoU'])}**: dari seluruh area yang ditandai banjir oleh aplikasi atau oleh mask, "
        f"sekitar {number(means['IoU'] * 100, 0)}% ditandai oleh keduanya.\n"
        f"- **Dice {number(means['Dice Score'])}**: juga mengukur tumpang tindih, tetapi nilainya selalu sama "
        "dengan atau lebih tinggi dari IoU.\n"
        f"- **Akurasi {number(means['Pixel Accuracy'])}**: sekitar {number(means['Pixel Accuracy'] * 100, 0)} "
        "dari 100 piksel ditebak benar, termasuk piksel yang bukan banjir."
    )
    if baseline is None:
        st.info("Pembanding “semua banjir” tidak bisa dihitung karena ada file ground truth yang tidak terbaca.")
        return
    st.markdown("**Dibandingkan dengan menebak “semua banjir”**")
    st.table(pd.DataFrame(
        [[number(scores[m]) for m in METRICS] for scores in (means, baseline)],
        columns=[METRIC_LABELS[m] for m in METRICS], index=["Aplikasi", "Menebak semua banjir"],
    ))
    text = ("Pembanding ini menandai setiap piksel sebagai banjir tanpa melihat gambar, "
            "dan dihitung dari gambar yang sama. ")
    lower = [METRIC_LABELS[m] for m in METRICS if means[m] <= baseline[m]]
    if lower:
        st.warning(text + f"Pada dataset ini, aplikasi **tidak lebih baik** dari tebakan itu untuk: {', '.join(lower)}.")
    else:
        st.info(text + "Pada dataset ini, ketiga skor aplikasi lebih tinggi dari tebakan itu.")


def show_evaluation(name, df, info, running):
    scored = df.dropna(subset=METRICS)
    means = {m: scored[m].mean() for m in METRICS}
    columns = st.columns(4)
    for column, metric in zip(columns, METRICS):
        column.metric(f"Rata-rata {METRIC_LABELS[metric]}", number(means[metric]))
    columns[3].metric("Gambar dinilai", f"{len(scored)} dari {len(df)}")
    show_file_lists([(label, info.get(key)) for key, label in PAIRING_LABELS.items()])

    if scored.empty:
        st.info("Skor N/A karena belum ada gambar yang punya mask. "
                "Tambahkan mask lewat “Tambah mask” di panel kiri, lalu jalankan lagi.")
    else:
        show_meaning(means, session_baseline(name, df), len(scored))
        st.subheader("Grafik")
        left, right = st.columns(2)
        metric = left.selectbox("Metrik", METRICS, format_func=METRIC_LABELS.get, key="metric", disabled=running)
        kind = right.selectbox("Jenis grafik", list(CHART_LABELS), format_func=CHART_LABELS.get,
                               key="chart", disabled=running)
        chart = datasets.make_chart(df, metric, kind, indonesian=True)
        st.image(base64.b64decode(chart), width=760)

    st.subheader("Skor per gambar")
    table = df.rename(columns={"Image": "Gambar", **METRIC_LABELS, "Method": "Metode", "Note": "Catatan"})
    for label in METRIC_LABELS.values():
        table[label] = table[label].map(number)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Unduh CSV", df.to_csv(index=False, na_rep="N/A").encode("utf-8"),
                       file_name=f"{name}_hasil.csv", mime="text/csv", on_click="ignore", disabled=running)
    st.caption("File CSV memakai titik sebagai tanda desimal.")


def show_about():
    st.markdown("""
### Cara kerja
Aplikasi ini menandai area banjir pada foto udara dengan **threshold Otsu**:

1. Gambar diubah ke ukuran 512×512, dijadikan abu-abu (grayscale), lalu sedikit dihaluskan.
2. Metode Otsu mencari satu batas kecerahan yang paling baik memisahkan piksel gelap dan terang.
3. Piksel yang lebih terang dari batas itu ditandai sebagai banjir.

Jika file model U-Net tersedia, aplikasi memakai U-Net. Model itu **tidak disertakan**. Metode yang
benar-benar dipakai selalu ditulis di tab Hasil.

### Arti metrik
Skor dihitung dengan membandingkan prediksi dan **mask ground truth**, yaitu gambar hitam-putih yang
menandai area banjir sebenarnya.

| Metrik | Pertanyaan yang dijawab |
|---|---|
| IoU | Seberapa besar bagian yang ditandai keduanya dari seluruh area yang ditandai? |
| Dice | Seberapa mirip kedua area? Mirip IoU, tetapi nilainya sama atau lebih tinggi. |
| Akurasi | Berapa bagian piksel yang ditebak benar, termasuk yang bukan banjir? |

Tanpa mask, skor ditulis **N/A** dan tidak ikut rata-rata. Mask dipasangkan berdasarkan nama file,
misalnya `1.jpg` dengan `1.png`.

### Keterbatasan
- Otsu hanya melihat kecerahan. Atap, jalan, atau langit yang terang bisa ikut ditandai, dan air yang gelap bisa terlewat.
- Otsu selalu membagi gambar menjadi gelap dan terang, sehingga foto tanpa banjir pun bisa ditandai.
- Akurasi bisa tampak tinggi walaupun area banjirnya salah, jadi lihat juga IoU dan pembandingnya.
- Aplikasi ini untuk belajar, bukan untuk keputusan tanggap bencana.
""")


def show_sidebar(available, running):
    """Tampilkan panel kiri. Kembalikan (dataset terpilih atau None, tempat indikator kemajuan)."""
    with st.sidebar:
        st.image(os.path.join("static", "images", "MyPCD.png"), width=180)
        mode = st.radio("Sumber data", [EXISTING, NEW] if available else [NEW], key="mode", disabled=running)
        name = None
        if mode == EXISTING:
            name = st.selectbox("Dataset", list(available), key="dataset", disabled=running,
                                format_func=lambda n: f"{n} ({available[n]} gambar)")
            state.last_dataset = name
            with st.expander("Tambah mask"):
                st.file_uploader("Mask ground truth", FILE_TYPES, accept_multiple_files=True,
                                 key=upload_key("masks"), disabled=running, help=MASK_HELP)
        else:
            st.text_input("Nama dataset", key="new_name", disabled=running, placeholder="misalnya banjir_2026")
            st.file_uploader("Gambar", FILE_TYPES, accept_multiple_files=True,
                             key=upload_key("images"), disabled=running)
            st.file_uploader("Mask ground truth (opsional)", FILE_TYPES, accept_multiple_files=True,
                             key=upload_key("masks"), disabled=running, help=MASK_HELP)
            st.caption(f"Batas per sesi: {datasets.MAX_FILES} gambar, {datasets.MAX_FILES} mask, dan total "
                       f"{datasets.MAX_UPLOAD_MB} MB. Resolusi maksimal {datasets.MAX_MEGAPIXELS} megapiksel.")
        st.button("Jalankan Segmentasi", type="primary", width="stretch", key="run",
                  on_click=request_run, disabled=running)
        progress_slot = st.empty()
        st.button("Hapus data saya", width="stretch", key="delete", on_click=delete_my_data,
                  disabled=running or not available)
        return name, progress_slot


def prepare_selection(available):
    """Atur pilihan dataset sebelum widget dibuat."""
    goto = state.pop("goto", None)
    if goto in available:
        state.mode, state.dataset = EXISTING, goto
    if state.get("mode") == EXISTING and not available:
        del state["mode"]
    if available and state.get("dataset") not in available:
        last = state.get("last_dataset")
        state.dataset = last if last in available else next(iter(available))


def main():
    st.set_page_config(page_title="MyPCD: Segmentasi Area Banjir", layout="wide")
    st.html(COMPACT_TOP)
    prepare_session()
    available = list_datasets()
    prepare_selection(available)

    # Selama proses berjalan semua kontrol dinonaktifkan, karena interaksi akan menghentikan skrip
    job = state.pop("job", None)
    running = job is not None
    interrupted = state.pop("interrupted", False) and not running
    name, progress_slot = show_sidebar(available, running)

    st.title("Segmentasi Area Banjir")
    show_privacy_notice()
    # Wadah tetap, agar tab yang sedang dibuka tidak berpindah saat pesan muncul
    header = st.container()
    results_tab, evaluation_tab, about_tab = st.tabs(["Hasil", "Evaluasi", "Tentang"])

    df, info = None, {}
    with header:
        if interrupted:
            st.warning("Proses sebelumnya terhenti di tengah. Hasil yang belum lengkap tidak disimpan. "
                       "Klik “Jalankan Segmentasi” untuk mengulang.")
        elif not running and state.get("message"):
            show_message(state.message)
        if name:
            try:
                df, info = datasets.load_results(results_root(), name)
            except (OSError, ValueError, KeyError):
                st.error("Hasil tidak bisa dibaca. Jalankan segmentasi lagi.")
        for warning in info.get("warnings", []):
            st.warning(warning)

    has_results = df is not None and not df.empty
    with results_tab:
        if has_results:
            show_results(name, df, running)
        else:
            show_guide(bool(name))
    with evaluation_tab:
        if has_results:
            show_evaluation(name, df, info, running)
        else:
            show_guide(bool(name))
    with about_tab:
        show_about()

    if running:
        # Tetap True jika skrip dihentikan sebelum selesai
        state.interrupted = True
        state.message = None
        state.message = execute(job, progress_slot)
        state.interrupted = False
        st.rerun()


main()
