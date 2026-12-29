
# Implementasi Multi-Layer Perceptron (MLP) — Tugas Besar Jaringan Syaraf Tiruan

Repositori ini berisi implementasi **Multi-Layer Perceptron (MLP)** menggunakan **TensorFlow / Keras** untuk klasifikasi data tabular pada **Tugas Besar Jaringan Syaraf Tiruan** (Informatika — ITENAS).

## Informasi Mahasiswa

* Nama: Alfarezal Fathir Rivansyah
* NRP: 152024143
* Program Studi: Teknik Informatika — Institut Teknologi Nasional (ITENAS)
* Dosen Pengampu: Jasman Pardede

## Struktur Repositori

* `JaringanSyarafTiruanTubes.ipynb` — Notebook utama (Cell 1–9)
* `prediksi_test_mobile_price.csv` — Hasil inferensi `test.csv` (1.000 baris)
* `README.md` — Dokumentasi proyek

## Dataset

* **Mobile Price Classification (Utama — Kaggle):** `train.csv` (2.000 baris, 20 fitur, 4 kelas seimbang `0–3`) dan `test.csv` (1.000 baris tanpa label)
* **Telco Customer Churn (Cross-Testing 1 — Kaggle):** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7.043 baris, klasifikasi biner `Churn`)
* **Fetal Health Classification (Cross-Testing 2 — Kaggle):** `fetal_health.csv` (2.126 baris, klasifikasi 3 kelas `fetal_health`)

## Alur Notebook

* **Cell 1:** Import library & set `SEED = 42`
* **Cell 2:** Upload & load `train.csv` dan `test.csv`
* **Cell 3:** Split *stratified* **70/15/15** (1.400 / 300 / 300) + `StandardScaler` di-*fit* pada data *train* saja
* **Cell 4:** Definisi 3 varian MLP (`softmax`, `sparse_categorical_crossentropy`, `batch_size=32`, `epochs=50`, `EarlyStopping` `patience=10`)
  * `MLP-1 (Baseline)`: `Input(20) -> Dense(64, relu) -> Dense(32, relu) -> Dense(4, softmax)` | `Adam(1e-3)` | 3.556 params
  * `MLP-2 (Utama + Dropout)`: `Input(20) -> Dense(128, relu) -> Dropout(0.2) -> Dense(64, relu) -> Dense(4, softmax)` | `Adam(1e-3)` | 11.204 params
  * `MLP-3 (Deep + ELU + RMSprop)`: `Input(20) -> Dense(256, relu) -> Dense(128, elu) -> Dropout(0.2) -> Dense(64, relu) -> Dense(4, softmax)` | `RMSprop(1e-3)` | 46.788 params
* **Cell 5:** Training, evaluasi, & tabel perbandingan `results_df`
* **Cell 6:** Grafik *val_accuracy* & *val_loss*, *classification report*, & *confusion matrix* model terbaik
* **Cell 7:** Inferensi `test.csv` ke `prediksi_test_mobile_price.csv`
* **Cell 8:** Cross-testing `MLP-1` ke **Telco Customer Churn** (*drop* `customerID`, konversi `TotalCharges`, *one-hot encoding*, imputasi median, `Dense(1, sigmoid)`, `binary_crossentropy`)
* **Cell 9:** Cross-testing `MLP-1` ke **Fetal Health** (label `1,2,3 -> 0,1,2`, `Dense(3, softmax)`, `sparse_categorical_crossentropy`) & tabel gabungan `cross_all_df`

## Hasil Eksperimen

### Perbandingan 3 Varian MLP (Mobile Price Classification)

| Model                        | Params | Epochs | Waktu (s) | Best Val Loss | Test Loss | Test Acc | Macro F1 |
| :--------------------------- | -----: | -----: | --------: | ------------: | --------: | -------: | -------: |
| MLP-1 (Baseline)             |  3.556 |     34 |     16,06 |        0,1951 |    0,1718 |   0,9367 |   0,9366 |
| MLP-2 (Utama + Dropout)      | 11.204 |     39 |     13,24 |        0,1638 |    0,1681 |   0,9367 |   0,9365 |
| MLP-3 (Deep + ELU + RMSprop) | 46.788 |     15 |      7,47 |        0,2126 |    0,1936 |   0,9000 |   0,9002 |

`MLP-1` dipilih sebagai arsitektur terbaik karena menyamai akurasi tertinggi (0,9367) dengan Macro F1 tertinggi (0,9366) dan parameter paling sedikit (3.556).

### Cross-Testing Pola MLP-1

| Dataset                                  | Params | Epochs | Waktu (s) | Test Loss | Test Acc | Macro F1 |
| :--------------------------------------- | -----: | -----: | --------: | --------: | -------: | -------: |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` |  4.097 |     13 |     10,89 |    0,4204 |   0,7919 |   0,6963 |
| `fetal_health.csv`                     |  3.587 |     29 |     12,11 |    0,2879 |   0,8966 |   0,7968 |

## Cara Menjalankan

1. Buka `JaringanSyarafTiruanTubes.ipynb` di Google Colab (GPU T4).
2. Jalankan Cell 1–7 berurutan dengan mengunggah `train.csv` dan `test.csv` di Cell 2.
3. Jalankan Cell 8 (unggah `WA_Fn-UseC_-Telco-Customer-Churn.csv`) lalu Cell 9 (unggah `fetal_health.csv`).
