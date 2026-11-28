# Klasifikasi Kerapian Sepatu

Aplikasi web berbasis Flask untuk mengklasifikasikan gambar sepatu menjadi **rapi** atau **berantakan**. Aplikasi mengekstrak fitur warna, tekstur GLCM, dan tepi gambar, kemudian menjalankan model klasifikasi yang telah disiapkan.

## Fitur

- Uji gambar melalui kamera live atau upload foto.
- Kamera belakang menjadi pilihan awal; kamera depan dapat dipilih.
- Ambang peringatan dapat diatur dari 50% sampai 95% (default 70%).
- Peringatan visual, bunyi, dan getaran saat probabilitas berantakan mencapai ambang.
- Antarmuka responsif untuk desktop dan ponsel.

## Ringkasan data gambar

Dataset yang terkumpul berisi **213 gambar sepatu**, terdiri dari 109 gambar sepatu rapi dan 104 gambar sepatu berantakan. Data dibagi ke dalam tujuh kelompok dengan rincian berikut:

| Kelompok | Sepatu rapi | Sepatu berantakan | Subtotal |
| --- | ---: | ---: | ---: |
| Kelompok 1 | 19 | 14 | 33 |
| Kelompok 2 | 15 | 15 | 30 |
| Kelompok 3 | 15 | 15 | 30 |
| Kelompok 4 | 15 | 15 | 30 |
| Kelompok 5 | 15 | 15 | 30 |
| Kelompok 6 | 15 | 15 | 30 |
| Kelompok 7 | 15 | 15 | 30 |
| **Total** | **109** | **104** | **213** |

## Fitur yang digunakan setiap model

| Model | Jumlah fitur yang digunakan classifier | Rincian |
| --- | ---: | --- |
| Model 1 Baseline (SVM RBF) | 16 | 9 fitur warna RGB dan 7 fitur GLCM satu jarak |
| Model 2 Tuned (MLP Neural Net) | 37 | Semua fitur warna RGB/HSV, GLCM jarak 1 dan 4, serta fitur tepi |
| Model 3 Selected (Ensemble SVM + MLP) | 22 | Dipilih oleh RFE (Random Forest) dari 37 fitur; pipeline menerima 37 fitur lalu selector meneruskan 22 fitur ke classifier |

### Model 1 Baseline — 16 fitur

- **RGB (9):** `R_mean`, `R_std`, `R_skew`, `G_mean`, `G_std`, `G_skew`, `B_mean`, `B_std`, `B_skew`.
- **GLCM (7):** `contrast`, `energy`, `correlation`, `entropy`, `homogeneity`, `dissimilarity`, `ASM`.

### Model 2 Tuned — 37 fitur

- **RGB dan HSV (18):** `R_mean`, `R_std`, `R_skew`, `G_mean`, `G_std`, `G_skew`, `B_mean`, `B_std`, `B_skew`, `H_mean`, `H_std`, `H_skew`, `S_mean`, `S_std`, `S_skew`, `V_mean`, `V_std`, `V_skew`.
- **GLCM jarak 1 (7):** `contrast_d1`, `dissimilarity_d1`, `homogeneity_d1`, `ASM_d1`, `energy_d1`, `correlation_d1`, `entropy_d1`.
- **GLCM jarak 4 (7):** `contrast_d4`, `dissimilarity_d4`, `homogeneity_d4`, `ASM_d4`, `energy_d4`, `correlation_d4`, `entropy_d4`.
- **Tepi dan gradien (5):** `edge_density_total`, `edge_center_ratio`, `edge_orientation_entropy`, `gradient_mag_mean`, `gradient_mag_std`.

### Model 3 Selected — 22 fitur terpilih

Model 3 memakai fitur berikut setelah seleksi RFE:

`R_mean`, `R_std`, `R_skew`, `G_mean`, `G_std`, `B_mean`, `B_skew`, `H_mean`, `H_std`, `H_skew`, `S_mean`, `S_std`, `S_skew`, `V_mean`, `V_std`, `V_skew`, `ASM_d1`, `correlation_d1`, `dissimilarity_d4`, `correlation_d4`, `edge_density_total`, `edge_center_ratio`.

## Persiapan

Pastikan Python sudah terpasang. Letakkan file model pada lokasi berikut:

```text
model/model_sepatu_selected_v3.pkl
```

Struktur utama proyek:

```text
.
├── dataset/
│   ├── ekstraksi_fitur_sepatu_v1.csv  (opsional)
│   └── ekstraksi_fitur_sepatu_v2.csv  (opsional)
├── model/
│   ├── model_sepatu_baseline_v1.pkl   (hasil pelatihan)
│   ├── model_sepatu_tuned_v2.pkl      (hasil pelatihan)
│   └── model_sepatu_selected_v3.pkl
├── templates/
│   └── index.html
├── training/
│   ├── 01_ekstraksi_fitur.py
│   ├── 02_train_model_1_baseline.py
│   ├── 03_train_model_2_tuning.py
│   └── 04_train_model_3_selection.py
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
```

File CSV dan model baseline/tuned merupakan file opsional/hasil pelatihan dan tidak disertakan sebagai file kosong. Skrip di `training/` disiapkan sebagai placeholder kosong untuk diisi sendiri.

## Instalasi dan menjalankan

Buka PowerShell atau terminal di folder proyek, kemudian jalankan:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Setelah server berjalan, buka alamat berikut pada browser laptop:

```text
http://127.0.0.1:5000
```

## Akses dari ponsel

1. Hubungkan laptop dan ponsel ke jaringan Wi-Fi yang sama.
2. Cari alamat IP laptop dengan perintah `ipconfig` di PowerShell.
3. Buka `http://<IP-LAPTOP>:5000` dari browser ponsel, misalnya `http://192.168.1.10:5000`.
4. Jika Windows Firewall meminta izin, izinkan akses pada jaringan privat.

Upload foto dapat digunakan melalui jaringan lokal. Akses kamera biasanya memerlukan **HTTPS** atau konteks aman yang didukung browser; alamat HTTP dengan IP lokal dapat membuat browser menolak izin kamera.

## Catatan

- Model harus berupa bundle yang sesuai dengan aplikasi dan berisi pipeline, label encoder, serta urutan kolom fitur.
- Versi scikit-learn dikunci pada `1.6.1` di `requirements.txt` agar sesuai dengan versi saat model disimpan.
- Server bawaan Flask ditujukan untuk penggunaan lokal, bukan deployment produksi.
