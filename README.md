# City Network Traffic Forecasting — CSUI Datathon 2026 (Task 1)

Prediksi kecepatan lalu lintas (km/jam) untuk **1.260 ruas jalan** pada horizon
**+20, +40, dan +60 menit** (h5, h10, h15), berdasarkan riwayat kecepatan 1 jam
(15 langkah), teks event kota, dan graf jaringan jalan (adjacency 1.260 × 1.260).

Tim: **Nyawit'eam** — Fadhil Abithyasa Effendi (individu)

## Pendekatan

**Text-Conditioned Graph WaveNet** (±114 ribu parameter):

- **Temporal:** gated dilated convolution pada 15 langkah riwayat kecepatan
- **Spasial:** graph convolution dua arah pada adjacency resmi + adaptive adjacency dari node embedding
- **Teks event:** TF-IDF (unigram + bigram) → TruncatedSVD 96 dimensi, dilatih hanya dari teks training
- **Fitur statis ruas:** metadata dan geometri jalan dari `Roads1260.json`
- **Training:** AdamW, ReduceLROnPlateau, mixed precision, early stopping;
  split validasi berbasis waktu (10% terakhir tiap blok) dengan jeda 15 langkah untuk mencegah kebocoran

## Hasil

| Metrik (validasi) | MSE |
|---|---|
| Rata-rata | **27,36** |
| h5 (+20 menit) | 24,77 |
| h10 (+40 menit) | 27,40 |
| h15 (+60 menit) | 29,91 |

![Analisis training](assets/training_analysis.png)

## Struktur

```
notebooks/
  task1_final_text_conditioned_gwnet.ipynb   # notebook final
  experiments/                               # versi dan eksperimen sebelumnya
assets/
  training_analysis.png
```

## Cara menjalankan

1. Unduh dataset dari halaman kompetisi Kaggle (Datathon Task 1: City Network Traffic Forecasting).
   Dataset tidak disertakan di repo ini.
2. Ubah `DATA_DIR` di sel konfigurasi ke lokasi folder dataset.
3. Install dependensi: `pip install -r requirements.txt` (disarankan GPU, misalnya Google Colab).
4. Jalankan semua sel. Output: `submission.csv` (format `test_{sample}_h{horizon}_r{road}`).
