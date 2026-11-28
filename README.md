<div align="center">

<img src="assets/banner.svg" alt="Banner FreshSight" width="100%" />

# FreshSight

**Klasifikasi kesegaran apel, pisang, dan jeruk — dari satu citra buah menjadi model yang dapat dijelaskan dan siap deploy.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.x-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Internal bersih](https://img.shields.io/badge/Internal%20bersih-99.24%25-16a34a?style=flat-square)](#hasil-utama)
[![Eksternal](https://img.shields.io/badge/Eksternal-97.09%25-0ea5e9?style=flat-square)](#hasil-utama)

<a href="#ringkasan">Ringkasan</a> ·
<a href="#hasil-utama">Hasil</a> ·
<a href="#cara-kerja">Cara kerja</a> ·
<a href="#dataset">Dataset</a> ·
<a href="#mulai-cepat">Mulai cepat</a> ·
<a href="#roadmap">Roadmap</a>

</div>

---

## Ringkasan

FreshSight adalah proyek computer vision end-to-end untuk mengklasifikasikan kesegaran buah menjadi **enam kelas**:

`fresh_apple` · `rotten_apple` · `fresh_banana` · `rotten_banana` · `fresh_orange` · `rotten_orange`

Proyek ini menggabungkan:

- **CNN baseline** yang dilatih dari nol (hanya pembanding);
- **MobileNetV3Small** ringan dengan **transfer learning ImageNet**;
- **split bersih level crop** yang sadar near-duplicate (tanpa kebocoran crop/sumber);
- **fine-tune eksternal** pada AFQC apel + pisang overripe;
- **head 6 kelas yang dikalibrasi ulang** di atas fitur MobileNet beku untuk ketahanan eksternal;
- **Grad-CAM** plus fitur defek warna/tekstur untuk explainability;
- test eksternal terpisah yang dibekukan, sehingga data eksternal tidak pernah mencemari test set.

> **Protokol v2:** model dilatih dan dievaluasi pada split bersih level crop
> **5.107 train / 952 val / 918 test**, dengan **0 kebocoran cluster**, **0 kebocoran
> gambar sumber**, dan **0 near-duplicate test-train pada dHash ≤ 2**. Split lama 997
> objek dan angka 99,6% hanya disimpan sebagai konteks historis.

## Mengapa FreshSight?

| Fokus | Yang kami lakukan |
|---|---|
| **Bukan hanya akurasi** | Precision, recall, F1 per kelas, dan confusion matrix memperlihatkan kegagalan kelas minoritas. |
| **Evaluasi sadar kebocoran** | Split dibuat per cluster crop, gambar sumber, dan cluster gambar lama — bukan per gambar. |
| **Transfer learning** | MobileNetV3Small dimulai dari bobot ImageNet, lalu di-fine-tune dua tahap. |
| **Ketahanan eksternal** | Fine-tune eksternal + head yang dikalibrasi ulang; test eksternal tidak pernah dipakai untuk fitting. |
| **Prediksi dapat dijelaskan** | Grad-CAM menunjukkan area yang dilihat model; fitur defek menjelaskan *mengapa* buah disebut busuk. |
| **Pelaporan jujur** | Test eksternal 344 gambar dan sanity check 16 gambar Wikimedia dilaporkan terpisah. |

## Hasil Utama

| Model | Test internal (918) | Macro F1 internal | Test eksternal (344) | Macro F1 eksternal (3 kelas hadir) | Ukuran |
|---|---:|---:|---:|---:|---:|
| MobileNetV3Small penuh (10 + 15 epoch) | **99,24%** | 0,991 | 59,01% | 0,561 | 4,34 MB |
| + fine-tune eksternal (AFQC/pisang) | 88,78% | 0,843 | 95,64% | 0,955 | 10,05 MB |
| **+ head dikalibrasi ulang (final)** | **98,91%** | **0,981** | **97,09%** | **0,970** | 4,33 MB |
| CNN baseline (25 epoch) | **99,24%** | 0,985 | — | — | 5,16 MB |

- Test internal: **918 crop**, 95% CI MobileNet penuh **98,54–99,82%**.
- Test eksternal: **344 crop** — 116 fresh apple, 109 rotten apple, 119 rotten banana.
- Model final: `models_v2/mobilenetv3small_external_recalibrated.keras`.
- MobileNet penuh: `models_v2/mobilenetv3small.keras`.
- **Status CNN:** CNN baseline full 25 epoch **selesai**; `03` dan `05` sekarang penuh.
  CNN dan MobileNet sama-sama **99,24%** accuracy; MobileNet dipilih sebagai model final
  karena macro F1 lebih tinggi (**0,991 vs 0,985**), model lebih kecil (**4,34 vs 5,16 MB**),
  dan inferensi lebih cepat (**11,98 vs 16,90 ms**). CNN tetap dilaporkan sebagai pembanding.

**F1 eksternal per kelas (head final):**

| Kelas | Presisi | Recall | F1 |
|---|---:|---:|---:|
| `fresh_apple` | 1,000 | 0,914 | 0,955 |
| `rotten_apple` | 0,916 | 1,000 | 0,956 |
| `rotten_banana` | 1,000 | 1,000 | 1,000 |

Sisa **10 error eksternal** semuanya `fresh_apple → rotten_apple`; gap domain/warna apel
masih menjadi keterbatasan utama.

### Bentuk model final vs CNN baseline

**Model final** — `models_v2/mobilenetv3small_external_recalibrated.keras`:

```text
Input 224 × 224 × 3 (skala 0–1)
  → Rescaling(2, −1)
  → MobileNetV3Small (ImageNet) → 7 × 7 × 576
  → GlobalAveragePooling2D → 576
  → Dense(6, softmax)
```

Total **942.582 parameter**. Backbone sudah melewati stage 1/2 dan external fine-tune;
head final adalah linear classifier 6 kelas. Internal 98,91%, external 97,09%.

**CNN baseline** — `models_v2/cnn_baseline.keras`:

- dilatih **dari nol** pada clean split, **423.526 parameter**;
- **hanya pembanding**: bukan bagian model final, bukan external fine-tune, bukan ensemble;
- 99,24% internal / macro F1 0,985 / 7 error;
- MobileNet juga 99,24% / macro F1 0,991 / 7 error (4 error sama, 3 unik masing-masing);
  MobileNet dipilih final karena F1 lebih tinggi, model lebih kecil, dan lebih cepat.

> **Angka historis v1** (CNN 99,60% / MobileNet 99,20% / eksternal 90,99%) berasal dari
> split lama 997 objek level gambar dan **tidak sebanding** dengan hasil v2 level crop.
> Angka tersebut hanya disimpan sebagai konteks.

> **TFLite:** model final v2 sudah diekspor ke `models_v2/mobilenetv3small_external_recalibrated_{float32,float16,dynamic}.tflite` dan varian jeruk hijau ke `models_v2/mobilenetv3small_external_green_v2_float16.tflite`. File `models/*.tflite` adalah artefak v1 (historis).

> **Catatan Audit Metodologis:** Split v2 memang bebas duplikat `dHash <= 2`, tetapi audit lanjutan (`outputs/tables/00_audit_leakage_summary.csv`) masih menemukan **3,92%** *horizontal flip* (`flip dHash <= 2`) dan **18,3%** frame sangat mirip (`cos_sim > 0,98`). Selain itu, uraian "alasan tidak fresh" merupakan modul heuristik OpenCV pasca-prediksi yang belum divalidasi ground-truth (bukan keluaran head terlatih). Pelatihan ulang head rekalibrasi v2 yang bebas tumpang tindih validasi tersedia di `notebooks/train_v2_external_recalibration.py`.

## Demo

<p align="center">
  <img src="reports_v2/figures/04_kurva_mobilenet.png" width="48%" alt="Kurva training MobileNet" />
  <img src="reports_v2/figures/04_confusion_mobilenet.png" width="48%" alt="Confusion matrix MobileNet" />
</p>

<p align="center">
  <sub>Kiri: kurva training MobileNetV3Small penuh. Kanan: confusion matrix pada split bersih.</sub>
</p>

## Cara Kerja

```mermaid
flowchart LR
    A["Citra Pascal VOC + XML"] --> B["Parse box<br/>dedupe + klaster dHash"]
    B --> C["Split bersih level crop<br/>5.107 / 952 / 918"]
    C --> D["Crop + padding 5%<br/>resize 224x224"]
    D --> E["CNN baseline<br/>dari nol"]
    D --> F["MobileNetV3Small<br/>bobot ImageNet"]
    F --> G["Stage 1: backbone frozen<br/>latih head"]
    G --> H["Stage 2: unfreeze 40 layer terakhir<br/>fine-tune"]
    H --> I["Fine-tune eksternal<br/>AFQC + pisang"]
    I --> J["Head 6 kelas dikalibrasi ulang"]
    E --> K["Evaluasi<br/>metrik per kelas"]
    J --> K
    K --> L["Grad-CAM + fitur defek"]
    K --> M["TFLite v2<br/>(langkah berikutnya)"]
```

CNN baseline adalah model pembanding terpisah. Model final adalah **MobileNetV3Small
transfer learning + fine-tune eksternal + head linear** — bukan ensemble CNN/MobileNet.

## Dataset

| Dataset | Peran | Ukuran | Tautan |
|---|---|---:|---|
| Fruit-freshness-detection-dataset | Data utama Pascal VOC | 3.202 gambar / 3.093 unik / **6.977 crop** | [GitHub](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) |
| AFQC — Apple Fruit Quality Categorization | Fine-tune eksternal apel | 2.320 gambar | [GitHub](https://github.com/mustafa20999/AFQC) |
| Banana Images CNN — `over ripe` | Fine-tune eksternal pisang | 1.195 gambar | [GitHub](https://github.com/pratheesh3780/Banana_images_CNN) |
| Orange Fruit Image Dataset | Eksperimen jeruk (tidak dipakai di v2 final) | 15.000 gambar | [Mendeley](https://data.mendeley.com/datasets/zk4hzhtcdd/2) |

**Internal 6.977 crop:**

| Buah | Segar (fresh) | Busuk (rotten) | Total |
|---|---:|---:|---:|
| Apel | 1.726 | 178 | 1.904 |
| Pisang | 2.248 | 778 | 3.026 |
| Jeruk | 1.724 | 323 | 2.047 |
| **Total** | **5.698** | **1.279** | **6.977** |

**Split bersih:** train **5.107** · val **952** · test **918**. Audit: 0 kebocoran
cluster, 0 kebocoran gambar sumber, 0 near-duplicate test-train pada dHash ≤ 2,
0 duplikat persis.

**Set eksternal kanonik:** **3.456 crop** (2.993 train / 119 val / 344 test):
2.264 apel, 1.192 pisang, 0 jeruk. Total internal+eksternal = **10.433 crop**;
head final dilatih pada **5.107 + 2.993 = 8.100** crop.

> Dataset mentah tidak di-commit karena ukurannya besar. File `SOURCE.md` mendokumentasikan
> sumber, lisensi, dan pemetaan label. 16 gambar Wikimedia adalah sanity check, bukan benchmark.

## Mulai Cepat

```bash
git clone -b freshsight-v3 https://github.com/anandra00/FreshSight.git
cd FreshSight

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/FreshSight_v2.ipynb
```

Notebook mengharapkan dataset Pascal VOC di:

```text
materials/dataset/
├── JPEGImages/
└── Annotations/
```

atau set `DATASET_DIR` ke folder yang berisi kedua direktori tersebut.

### Muat model final

```python
import tensorflow as tf

model = tf.keras.models.load_model(
    "models_v2/mobilenetv3small_external_recalibrated.keras",
    compile=False,
)
classes = [
    "fresh_apple", "rotten_apple",
    "fresh_banana", "rotten_banana",
    "fresh_orange", "rotten_orange",
]
```

Checkpoint MobileNet penuh ada di `models_v2/mobilenetv3small.keras`; checkpoint
hasil fine-tune eksternal ada di `models_v2/mobilenetv3small_external.keras`.

## Struktur Proyek

<details>
<summary><b>Klik untuk membuka struktur lengkap</b></summary>

```text
FreshSight/
├── assets/
│   └── banner.svg
├── data/
│   ├── external_test/          # 16 gambar Wikimedia untuk sanity check
│   ├── crops/                  # crop hasil generate (di-ignore)
│   └── crops_external/         # crop eksternal (di-ignore)
├── materials/
│   └── dataset/                # dataset mentah (di-ignore)
│       ├── JPEGImages/
│       ├── Annotations/
│       ├── AFQC_apple/
│       ├── Banana_overripe/
│       └── orange_external/
├── models/                     # artefak historis v1
├── models_v2/
│   ├── cnn_baseline.keras      # baseline full 25 epoch
│   ├── mobilenetv3small.keras
│   ├── mobilenetv3small_external.keras
│   └── mobilenetv3small_external_recalibrated.keras
├── notebooks/
│   ├── FreshSight_v2.ipynb     # notebook utama v2
│   ├── FreshSight.ipynb        # notebook historis v1
│   └── ...                     # skrip eksperimen eksternal v1
├── reports/                    # laporan historis v1
├── reports_v2/
│   ├── 04_mobilenetv3_metrics.json
│   ├── 10_external_finetune.json
│   ├── 10_head_recalibration.json
│   ├── 10_*_predictions.csv
│   └── figures/
├── .gitignore
├── PROGRESS.md
├── README.md
└── requirements.txt
```

</details>

Checkpoint stage (`models_v2/*_stage*.keras`) dan cache fitur
(`reports_v2/*_head_features.npz`) bersifat lokal/di-ignore.

## Catatan Eksperimen

- **Split internal bersih:** 5.107 train / 952 val / 918 test; 0 kebocoran cluster/sumber.
- **MobileNetV3Small penuh:** 10 epoch stage 1 + 15 epoch stage 2; test internal 99,24%,
  macro F1 0,991, 95% CI 98,54–99,82%.
- **Fine-tune eksternal:** 2.993 train eksternal (2.544 fit + 449 holdout), val eksternal 119;
  **850 contoh fresh apple sulit** di-upweight; LR 5e-5; early stopping memilih epoch 1.
  External mentah 95,64%; internal turun ke 88,78% (domain shift/forgetting).
- **Head dikalibrasi ulang:** head logistik 6 kelas (C=0,1) di fitur GAP beku, dilatih pada
  internal train + external train (8.100 crop), divalidasi pada internal val + external val +
  holdout. Internal 98,91%, eksternal 97,09%.
- **Test eksternal 344 tidak pernah dipakai untuk fitting atau pemilihan model.**
- **CNN baseline:** full 25 epoch selesai; test internal 99,24%, macro F1 0,985, 7 error.
  `03`/`05` sekarang penuh. CNN dan MobileNet sama-sama 99,24% accuracy; MobileNet
  dipilih final karena macro F1 lebih tinggi dan model lebih kecil/cepat.
- Notebook v1 dan laporan v1 disimpan untuk perbandingan historis; jangan campur split
  997 objek dengan split bersih v2.

## Keterbatasan

- **Gap domain apel:** head final masih memiliki **10 error eksternal**, semuanya fresh apple
  diprediksi rotten apple. Audit menunjukkan apel segar on-tree berwarna pucat/pink, buah
  kecil/terhalang, dan pencahayaan berbeda — perlu data apel segar yang lebih beragam.
- **Cakupan test eksternal:** test eksternal 344 hanya berisi apel dan pisang; **tidak ada
  jeruk**. Ketahanan jeruk secara eksternal belum terbukti.
- **Data jeruk:** dataset Mendeley 15 ribu gambar ditautkan tetapi tidak dipakai di model
  final v2; eksperimen jeruk sebelumnya bersifat colour-separable dan bukan benchmark dunia nyata.
- **Pemilihan model:** CNN dan MobileNet sama-sama 99,24% accuracy; CNN tetap pembanding,
  sedangkan MobileNet dipilih sebagai final karena macro F1 lebih tinggi (0,991 vs 0,985),
  lebih kecil, dan lebih cepat.
- **TFLite:** model final v2 tersedia dalam format `float32`, `float16`, dan `dynamic` di `models_v2/`; artefak di `models/` bersifat historis v1.
- **Explainability alasan defek:** penjelasan bercak/tekstur dihitung oleh heuristik OpenCV terpisah (bukan head klasifikasi terlatih) dan belum dievaluasi terhadap anotasi ground-truth alasan.
- **Audit near-duplicate lanjutan:** pada clean split v2 (`n=918`), masih tersisa 3,92% mirror-flip dan 18,3% kemiripan embedding tinggi (`cos_sim > 0,98`); lihat `outputs/tables/00_audit_leakage_summary.csv`.
- 16 gambar Wikimedia adalah sanity check, bukan benchmark; terlalu kecil untuk klaim statistik.
- Klasifikasi bersifat **satu crop → satu label**. Tumpukan buah memerlukan detektor/pipeline
  multi-crop.

## Roadmap

- [x] Split bersih level crop dengan audit kebocoran
- [x] Training penuh MobileNetV3Small 10 + 15
- [x] Fine-tune eksternal (AFQC + pisang overripe)
- [x] Head 6 kelas yang dikalibrasi ulang untuk ketahanan eksternal
- [x] Metrik per kelas + audit error eksternal
- [ ] Tambah data apel segar on-tree yang beragam (pucat/pink, terhalang, cahaya berbeda)
- [ ] Tambah data latih/test jeruk eksternal
- [x] Perbandingan CNN 25 epoch penuh vs MobileNetV3
- [x] Ekspor model final v2 ke TFLite (`models_v2/*.tflite`)
- [ ] Deteksi multi-buah + klasifikasi per buah

## Ucapan Terima Kasih

Proyek ini menggunakan dataset dan sumber terbuka berikut:

- [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset)
- [AFQC — Apple Fruit Quality Categorization](https://github.com/mustafa20999/AFQC)
- [Banana Images CNN](https://github.com/pratheesh3780/Banana_images_CNN)
- [Orange Fruit Image Dataset for Classification](https://data.mendeley.com/datasets/zk4hzhtcdd/2)
- Gambar Wikimedia Commons untuk sanity check 16 gambar

Lisensi dataset mengikuti sumber masing-masing. Kode dan notebook merupakan bagian dari proyek akademik FreshSight.

---

<div align="center">
  <sub>Dibuat untuk klasifikasi kesegaran buah yang dapat dijelaskan dan siap deploy.</sub>
</div>
