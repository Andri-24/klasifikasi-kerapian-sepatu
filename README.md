# Klasifikasi Kerapian Sepatu

Aplikasi web berbasis Flask untuk mengklasifikasikan gambar sepatu menjadi **rapi** atau **berantakan**. Aplikasi mengekstrak fitur warna, tekstur GLCM, dan tepi gambar, kemudian menjalankan model klasifikasi yang telah disiapkan.

## Fitur

- Uji gambar melalui kamera live atau upload foto.
- Kamera belakang menjadi pilihan awal; kamera depan dapat dipilih.
- Ambang peringatan dapat diatur dari 50% sampai 95% (default 70%).
- Peringatan visual, bunyi, dan getaran saat probabilitas berantakan mencapai ambang.
- Antarmuka responsif untuk desktop dan ponsel.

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
