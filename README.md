# Eksperimen_SML_fadhil_fajri_raht1hr

Eksperimen data dan otomatisasi preprocessing untuk Proyek Akhir kelas **Membangun Sistem Machine Learning** (Dicoding).

## Dataset
Dataset yang digunakan adalah **Breast Cancer Wisconsin (Diagnostic)** dari `sklearn.datasets` (569 baris, 30 fitur numerik, target biner `0` = malignant dan `1` = benign), disimpan sebagai `namadataset_raw/dataset.csv`.

## Struktur Folder
```text
Eksperimen_SML_fadhil_fajri_raht1hr/
├── .github/workflows/preprocessing.yml
├── namadataset_raw/
│   └── dataset.csv
└── preprocessing/
    ├── Eksperimen_fadhil_fajri_raht1hr.ipynb
    ├── automate_fadhil_fajri_raht1hr.py
    └── dataset_preprocessing/
        ├── train.csv
        └── test.csv
```

## Menjalankan Preprocessing Otomatis
```bash
python preprocessing/automate_fadhil_fajri_raht1hr.py
```
Skrip ini menghapus duplikat, mengisi nilai kosong dengan median, menangani outlier dengan metode IQR clipping, membagi data latih/uji secara stratified (80/20), melakukan `StandardScaler` pada fitur, lalu menyimpan `train.csv` dan `test.csv` ke `preprocessing/dataset_preprocessing/`.
