# Ringkasan Eksekutif Evaluasi FreshSight

## 1. Hasil Utama (Angka Terverifikasi)

| Model | Internal Test (`n=918`) Acc / Macro F1 (95% Cluster CI) | Leak-Free Int (`n=734`) Acc | External AFQC+Banana (`n=344`) Acc / F1 | Mendeley Orange Zero-Shot (`n=400`) 6-cls / Bin | FLOPs / Ukuran Keras |
|---|---:|---:|---:|---:|---:|
| **CNN Baseline** | 99,24% / 0,9846 `[98,58-99,75%]` | 99,05% | 38,08% / 0,2557 *(zero-shot)* | 50,50% / 85,50% | 1.483 M / 4,93 MiB |
| **MobileNetV3Small (Internal)** | **99,24%** / **0,9910** `[98,54-99,82%]` | **99,05%** | 59,01% / 0,5606 *(zero-shot)* | **74,00%** / 87,50% | **116 M** / 4,14 MiB |
| **MobileNetV3Small (Final Recal.)** | 98,91% / 0,9807 `[98,04-99,55%]` | 98,64% | **97,09%** / **0,9704** *(in-domain ext)* | 60,75% / **95,75%** | **116 M** / 4,13 MiB |

- **Uji Statistik (McNemar & Bootstrap 2.000 resampling):** Pada test internal (`n=918`), selisih CNN vs MobileNetV3Small **tidak signifikan secara statistik** (`McNemar exact p = 1,000`; $\Delta\text{Macro F1} = +0,0063$, 95% CI `[-0,0036, +0,0207]`). Namun pada uji *zero-shot* eksternal (`n=344`), MobileNetV3Small mengungguli CNN secara **sangat signifikan** (`p = 7,75e-20`, $\Delta\text{Acc} = +20,93$ pp, $\Delta\text{F1} = +0,3049$).
- **Deployment TFLite (Model Final):** Konversi **TFLite `float16`** menurunkan ukuran menjadi **1,82 MiB** (-56%), mempercepat inferensi CPU `batch=1` menjadi **1,57 ms/citra (635 FPS)** tanpa penurunan akurasi internal (**99,02%**, eksternal **96,80%**). Sebaliknya, **INT8 PTQ naif gagal berat** (akurasi internal anjlok ke **71,90%** akibat sensitivitas aktivasi `hard-swish`).

## 2. Model Terbaik & Alasan Pemilihan

- **Untuk Deployment Produksi (Web/Mobile):** **`mobilenetv3small_external_recalibrated` dalam format TFLite `float16`** (1,82 MiB, 1,57 ms CPU, 12,8x lebih hemat FLOPs dibanding CNN, terkalibrasi baik dengan ECE internal 0,0088 dan eksternal 0,0122, serta unggul telak pada apel/pisang eksternal dan akurasi biner jeruk Mendeley 95,75%).
- **Catatan Penting (Trade-off):** Jika target operasi memiliki noise sensor tinggi atau domain jeruk multi-kelas tanpa fine-tune ulang, **`mobilenetv3small` (Internal) + Temperature Scaling ($T=0,451$)** terbukti jauh lebih tahan terhadap perturbasi Gaussian noise (-16,0 pp vs -44,7 pp) dan mempertahankan akurasi 6-kelas jeruk *zero-shot* lebih tinggi (74,00% vs 60,75%).

## 3. Lima Kelemahan Terbesar

1. **Kebocoran Data Tersisa & Bias Dataset Internal ("Clever Hans"):** Audit independen menemukan **36 crop test internal (3,9%)** adalah cermin horizontal (`flip dHash <= 2`) dari train dan **168 (18,3%)** memiliki kesamaan kosinus embedding > 0,98 (frame berurutan sesi sama). Selain itu, `rotten_apple` dan `rotten_orange` VOC 2x lebih besar dan 4,8-5,7x lebih sering berlatar putih studio dibanding buah segar. Pada AFQC eksternal, pasangan `Test` merupakan cermin horizontal dari `Train`.
2. **Kerentanan Domain Shift & Absennya Data Latih Eksternal Jeruk:** Tanpa data eksternal, akurasi anjlok 38-61 pp (CNN 38,08%, MobileNet 59,01%). Penambahan data eksternal apel+pisang tanpa jeruk justru menurunkan akurasi 6-kelas *zero-shot* jeruk Mendeley dari 74,00% ke 60,75% (39,0% jeruk busuk diprediksi apel busuk).
3. **Penurunan Ketahanan Noise pada Model Final:** Fine-tune eksternal beraugmentasi ringan dan head linear tanpa *label smoothing* membuat model final kehilangan ketahanan terhadap *Gaussian noise* (-44,7 pp pada S3) dan kompresi JPEG berat (-22,3 pp) dibanding MobileNet internal (-16,0 pp dan -12,0 pp).
4. **Label Noise pada VOC & Ketiadaan Ground-Truth "Alasan Tidak Fresh":** 3 dari 7 error bersama pada test internal (`2164.jpg`, `3191.jpg`, `2712.jpg`) terverifikasi visual sebagai salah label anotasi VOC. Penjelasan "alasan tidak fresh" masih heuristik OpenCV tanpa validasi ground-truth.
5. **Reproducibility & Celah Metodologi Minor:** Evaluasi single-seed (`SEED=42`), inkonsistensi 3 decoder citra (`tf.io` vs `PIL` vs `cv2`), kontaminasi `ext_holdout` (449) di dalam `ext_train` saat pemilihan `C` pada rekalibrasi head, serta angka `61,34%` di tabel laporan lama berasal dari folder ganda 688 file (bukan 344 kanonik = 59,01%).

## 4. Lima Perbaikan Paling Berdampak (Prioritas & Estimasi Usaha)

| Prioritas | Perbaikan | Dampak Utama | Estimasi Usaha |
|---:|---|---|---|
| **1** | **Split ulang *flip-invariant* + *embedding-clustered* (`cos_sim < 0,95`) + bersihkan 3+ *label noise* VOC & cermin AFQC** | Validitas ilmiah penuh untuk jurnal Q1/Q2; menghilangkan inflasi akurasi internal & eksternal | Sedang (1-2 hari; perlu retrain ~15 mnt di GPU) |
| **2** | **Tambahkan data eksternal jeruk (Mendeley / foto lapangan) + apel on-tree beragam, lalu rekalibrasi head pada fitur teraugmentasi** | Menutup celah domain jeruk (60,75% -> >90%) & sisa 10 error `fresh_apple` on-tree; memulihkan ketahanan noise | Sedang (2-3 hari) |
| **3** | **Standardisasi pipeline inferensi tunggal (`tf.io` / TFLite `float16`) + opsi *Reject/Uncertain* ($\tau = 0,85$)** | Menghilangkan selisih prediksi antar decoder; opsi reject mengangkat akurasi eksternal menjadi **99,07% pada coverage 94,19%** (internal **99,22%** pada coverage 98,37%) | Rendah (0,5 hari) |
| **4** | **Jalankan evaluasi multi-seed (3-5 seed) + ablasi *end-to-end* (augmentasi, `aux_head`, `label_smoothing`) di GPU** | Memberikan `mean +- std` statistik yang kuat dan bukti kausal tiap komponen arsitektur | Sedang (0,5 hari di GPU Colab/T4) |
| **5** | **Integrasi detektor multi-buah ringan (YOLO-nano/RT-DETR) + anotasi multi-label subtipe defek (bercak, jamur, keriput, memar)** | Mengubah sistem dari *single-crop* + heuristik OpenCV menjadi sistem deteksi-dan-diagnosis *end-to-end* tervalidasi | Tinggi (1-2 minggu) |
