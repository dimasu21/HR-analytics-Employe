# HR Analytics Employee Attrition - Dashboard & Prediksi

## Deskripsi
Proyek ini adalah sebuah aplikasi web interaktif yang dikembangkan menggunakan **Flask** untuk melakukan analisis data HR (Human Resources) dan memprediksi kemungkinan *churn* atau mundurnya karyawan (*Employee Attrition*). Aplikasi ini menawarkan visualisasi data analitik profesional menggunakan Plotly serta pemodelan *Machine Learning* berbasis **Random Forest Classifier** yang siap digunakan untuk memprediksi potensi pengunduran diri dari seorang karyawan.

## Fitur Utama
1. **Dashboard Interaktif**: Menampilkan ringkasan metrik utama (KPI) seperti total karyawan, persentase tingkat *attrition*, rata-rata usia, serta rata-rata gaji. Dilengkapi dengan visualisasi grafis persebaran *attrition* bedasarkan umur, departemen, dan jabatan kerja.
2. **Analisis Mendalam (EDA)**: Halaman khusus yang menyajikan insight tambahan dan hubungan berbagai faktor seperti *Work-Life Balance*, jam lembur, kepuasan kerja, jarak tempat kerja, serta metrik *Feature Importance* (tingkat penentu utama karyawan mundur berdasarkan model AI).
3. **Prediksi Karyawan (Machine Learning)**: Alat deteksi dini (*Early Warning System*) berbasis ML yang memungkinkan pengguna atau HR untuk memprediksi probabilitas keluarnya seorang karyawan dengan memasukkan parameter spesifik seperti umur, pendapatan, pengalaman kerja, lembur, dsb.
4. **Eksplorasi Data**: Halaman khusus kueri data karyawan dalam format tabel dengan fitur pencarian, filter departemen, dan status *attrition*.
5. **Dukungan Pelokalan (Lokal)**: Antarmuka aplikasi dibuat ramah pengguna dengan tampilan bahasa yang sudah diatur ke bahasa Indonesia untuk mempermudah HR lokal.

## Teknologi yang Digunakan
- **Web Framework Backend**: Python & Flask (v3.1.1)
- **Model Machine Learning**: Scikit-Learn (v1.6.1) - Random Forest
- **Data Manipulation**: Pandas (v2.2.3) & NumPy (v2.2.5)
- **Data Visualization**: Plotly (v6.0.1) & Plotly Express

## Prasyarat
Pastikan komputer Anda sudah terinstal Python 3.x dan `pip` untuk manajemen pustakanya.

## Panduan Instalasi & Menjalankan Proyek

1. **Buka Terminal & Masuk ke Direktori Proyek**
   Masuk ke folder proyek Anda di terminal/CMD:
   ```bash
   cd "d:\portofolio_2026\HR Analytics Employee Attrition"
   ```

2. **Buat dan Aktifkan *Virtual Environment* (Opsional, sangat disarankan)**
   Untuk Windows (Command Prompt atau PowerShell):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependensi Proyek**
   Install pustaka Python yang dibutuhkan dari file `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Aplikasi**
   Setelah semua dependensi terpasang, jalankan perintah ini:
   ```bash
   python app.py
   ```

5. **Akses Dashboard**
   Buka *web browser* Anda (Chrome/Firefox/Edge) lalu kunjungi alamat:
   [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Struktur Direktori Utama
- `app.py` : Berisi konfigurasi routing utama Flask untuk seluruh halaman aplikasi.
- `model.py` : Berisi kelas `AttritionModel` yang bertugas untuk memuat dataset pendukung ML,  melakukan *preprocessing*, serta melatih (training) model pengklasifikasi *Random Forest*.
- `translations.py` : File konfigurasi (kamus) multi-bahasa yang menangani transisi ke dalam bahasa Indonesia/Inggris.
- `requirements.txt` : Berisi daftar package dan daftar versi *library* Python yang digunakan di dalam proyek ini.
- `WA_Fn-UseC_-HR-Employee-Attrition.csv` : Dataset awal/histori data karyawan yang digunakan untuk eksperimen data.
- `ibm-hr-analytics-employee-attrition-performance.ipynb` : File notebook berisi proses dan eksplorasi data untuk pengembangan model lebih lanjut.
- `templates/` : Folder tempat penyimpanan *template* halamaan HTML.
- `static/` : Folder tempat melampirkan berkas statik seperti elemen CSS, aset *image*, dan JS khusus.

---
*Dokumentasi ini dikhususkan untuk mempermudah deploy, dan merangkum segala proses pemodelan Machine Learning bagi tim pengembang di masa mendatang.*
