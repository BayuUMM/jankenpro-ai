# JankenPro AI ✊✋✌️

Game suit (batu-gunting-kertas) melawan komputer dengan pengenalan gestur tangan berbasis deep learning.

**Demo langsung:** (isi setelah deploy)

## Deskripsi Proyek

### Latar Belakang
Pengenalan gestur tangan (*hand gesture recognition*) adalah salah satu penerapan *computer vision* yang banyak dipakai pada antarmuka interaktif, mulai dari game, kontrol perangkat tanpa sentuhan, hingga bahasa isyarat. Permainan suit (batu-gunting-kertas) dipilih karena aturannya sederhana dan hasilnya langsung terlihat, sehingga cocok untuk menguji kemampuan model mengenali gestur dari foto.

### Tujuan
1. Membangun model deep learning yang dapat mengenali tiga gestur tangan: **batu** (`fist`), **kertas** (`palm`), dan **gunting** (`peace`).
2. Membandingkan dua pendekatan: **Custom CNN** yang dilatih dari awal dan **MobileNetV2** dengan *transfer learning*.
3. Menerapkan model tersebut ke dalam aplikasi web interaktif berupa game suit melawan komputer.

### Fitur Aplikasi
- Ambil foto langsung dari kamera atau unggah foto.
- Model menebak gestur, komputer memilih gerakan acak, lalu hasil menang/kalah/seri dan skor ditampilkan.
- Pilihan model (Custom CNN atau MobileNetV2) untuk membandingkan tebakan pada gestur yang sama.
- Grafik probabilitas tiap kelas dan riwayat ronde.
- Tab perbandingan model berisi tabel dan grafik metrik evaluasi.
- Ambang keyakinan 60%: jika model kurang yakin, pengguna diminta mengulang foto.
- Tampilan responsif (nyaman dibuka di laptop maupun HP).

## Struktur Repositori

```
jankenpro-ai/
├── app.py                          # aplikasi web Streamlit
├── requirements.txt                # dependensi
├── README.md
├── models/
│   ├── custom_cnn.keras
│   ├── mobilenetv2.keras
│   └── classes.txt
├── notebooks/
│   └── JankenPro_01_Training.ipynb # proses pengambilan data, training, evaluasi
└── results/
    └── hasil_perbandingan.csv
```

## Langkah-langkah Instalasi

Prasyarat: Python 3.10 atau lebih baru dan Git.

```bash
git clone https://github.com/BayuUMM/jankenpro-ai.git
cd jankenpro-ai
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

> **Catatan:** model disimpan dengan versi TensorFlow/Keras dari Google Colab. Jika model gagal dimuat, samakan versi `tensorflow` di `requirements.txt` dengan versi yang dipakai saat training.

### Menjalankan Ulang Training
Buka `notebooks/JankenPro_01_Training.ipynb` di Google Colab, aktifkan GPU (T4), lalu jalankan semua sel dari atas ke bawah.

## Deskripsi Model

Kedua model memakai data split, ukuran input (224×224), dan augmentasi yang sama, sehingga perbandingannya adil.

### 1. Custom CNN (dari awal)
- 4 blok `Conv2D` (32, 64, 128, 128 filter) + `BatchNormalization` + `MaxPooling`
- `GlobalAveragePooling2D`, `Dense(128)`, `Dropout(0.4)`, lalu `Dense(3, softmax)`
- ±259 ribu parameter
- Optimizer Adam (lr 1e-3), `EarlyStopping` dan `ReduceLROnPlateau`, maksimum 20 epoch

### 2. MobileNetV2 (transfer learning)
- Bobot awal ImageNet, kepala klasifikasi baru (`GlobalAveragePooling2D`, `Dropout(0.3)`, `Dense(3, softmax)`)
- **Tahap 1:** base dibekukan, dilatih 8 epoch (lr 1e-3)
- **Tahap 2:** *fine-tuning* 30 layer teratas, 6 epoch (lr 1e-5)
- ±2,26 juta parameter

### Augmentasi (hanya saat training)
Rotasi, zoom, translasi, perubahan brightness, dan perubahan contrast.

## Dataset

- **Sumber:** HaGRID (HAnd Gesture Recognition Image Dataset), versi *classification 512p* di HuggingFace: [`Jayabalambika/hagrid-classification-512p-dataset`](https://huggingface.co/datasets/Jayabalambika/hagrid-classification-512p-dataset)
- **Kelas yang dipakai:** `fist` (batu), `palm` (kertas), `peace` (gunting)
- **Jumlah:** 3.000 gambar per kelas, total 9.000 gambar, diperkecil ke 224×224
- **Pembagian data (stratified, seed 42):**

| Bagian | Jumlah |
|---|---|
| Training (80%) | 7.200 |
| Validasi (10%) | 900 |
| Test (10%) | 900 |

Data tidak disertakan di repositori. Notebook mengunduhnya otomatis dari HuggingFace.

## Hasil dan Analisis

### Perbandingan Metrik (data test, 900 gambar)

| Model | Akurasi | F1 (macro) | Parameter | Inferensi (ms/gambar) | Training (menit) |
|---|---|---|---|---|---|
| Custom CNN | 0.9511 | 0.9511 | 259.139 | 1.42 | 10.55 |
| MobileNetV2 | 0.9567 | 0.9566 | 2.261.827 | 3.93 | 4.34 |

### Metrik per Kelas

**Custom CNN**

| Kelas | Precision | Recall | F1-score |
|---|---|---|---|
| fist | 0.9417 | 0.9700 | 0.9557 |
| palm | 0.9790 | 0.9333 | 0.9556 |
| peace | 0.9344 | 0.9500 | 0.9421 |

**MobileNetV2**

| Kelas | Precision | Recall | F1-score |
|---|---|---|---|
| fist | 0.9610 | 0.9867 | 0.9737 |
| palm | 0.9625 | 0.9400 | 0.9511 |
| peace | 0.9465 | 0.9433 | 0.9449 |

### Grafik Training

![Kurva training](results/training_curves.png)

### Confusion Matrix

| Custom CNN | MobileNetV2 |
|---|---|
| ![CM CNN](results/confusion_matrix_cnn.png) | ![CM MobileNetV2](results/confusion_matrix_mobilenetv2.png) |

### Analisis
- **Akurasi hampir setara.** MobileNetV2 unggul tipis (95,67% vs 95,11%), selisih sekitar 5 gambar dari 900 data test. Perbedaan sekecil ini belum cukup untuk menyatakan satu model jauh lebih baik.
- **Mengapa selisihnya kecil?** Tugasnya relatif mudah (3 kelas dengan bentuk tangan yang jelas berbeda) dan datanya cukup banyak (9.000 gambar), sehingga CNN yang dilatih dari awal pun mampu belajar dengan baik. Keunggulan *transfer learning* biasanya lebih terasa pada data yang sedikit atau kelas yang lebih rumit.
- **Kurva training.** MobileNetV2 sudah kuat sejak epoch awal karena memakai bobot ImageNet, dan akurasinya naik lagi setelah tahap *fine-tuning* dimulai. Custom CNN mulai dari akurasi rendah (sekitar tebakan acak) lalu naik cepat setelah beberapa epoch. Pada kedua model tidak terlihat *overfitting*: garis training dan validasi berdekatan dan sama-sama membaik. Kurva loss Custom CNN belum sepenuhnya mendatar di epoch ke-20, sehingga masih mungkin membaik dengan training lebih lama.
- ***Trade-off*.** Custom CNN jauh lebih kecil (±9 kali lebih sedikit parameter) dan prediksinya lebih cepat (1,42 ms vs 3,93 ms per gambar, diukur pada GPU Colab). MobileNetV2 lebih cepat dilatih (4,34 vs 10,55 menit) karena hanya perlu *fine-tuning*.
- **Kelas tersulit.** Kelas `peace` memiliki precision terendah pada kedua model, sedangkan recall kelas `palm` paling rendah. Hal ini masuk akal karena posisi jari yang terbuka pada `palm` dan `peace` dapat terlihat mirip pada sudut atau pencahayaan tertentu.

### Keterbatasan
- Model dilatih pada foto dari dataset HaGRID, sehingga performa pada kamera, pencahayaan, dan latar yang berbeda dapat lebih rendah dari angka di atas.
- Model hanya mengenal 3 gestur. Gestur lain tetap dipaksa masuk ke salah satu kelas, sehingga dipakai ambang keyakinan 60% untuk menolak tebakan yang kurang yakin.
- Satu foto hanya berisi satu tangan.

### Rencana Pengembangan
- Menambah kelas "bukan gestur" untuk menolak gambar yang tidak relevan.
- Melatih lebih lama dan menyetel hiperparameter untuk Custom CNN.
- Mengevaluasi model pada foto dari webcam sendiri.

## Demo

Tautan: (isi setelah deploy)

## Pembuat

Bayu Febryan Palolongi (NIM 202510370110154), Informatika, Universitas Muhammadiyah Malang.
Proyek Ujian Akhir Pembelajaran Mesin 2026.

## Referensi
- Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., Makhliarchuk, A. *HaGRID: HAnd Gesture Recognition Image Dataset*. WACV 2024.
- Sandler, M., et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018.