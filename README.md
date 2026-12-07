# Unsupervised Machine Learning (UML) for Galaxy Morphological Classification

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![MNRAS](https://img.shields.io/badge/MNRAS-Lazar%20et%20al.%202023-darkred)](https://doi.org/10.1093/mnras/stad224)

An end-to-end, multi-band **Unsupervised Machine Learning (UML)** framework for automated galaxy morphological classification and anomaly discovery in wide-field astronomical surveys. 

Building upon the patch-based manifold learning methodology originally introduced by [Hocking et al. (2018)](https://doi.org/10.1093/mnras/stx2351) and [Martin et al. (2020)](https://doi.org/10.1093/mnras/stz3006), this pipeline combines local spatial-frequency feature extraction with global structural metrics, dimensionality reduction, and hierarchical/partitional clustering. It autonomously groups massive, unlabelled galaxy datasets into **~150–500 high-purity morphological micro-clusters**—ranging from grand-design spirals, barred disks, and early-type spheroids to dwarf galaxies, low-surface-brightness (LSB) systems, and interacting/lensing anomalies—requiring **zero pre-labelled training data**.

The codebase has been tested, refactored, and validated on **Hyper Suprime-Cam (HSC-SSP; Rubin-LSST-like)** and **Euclid** imaging surveys (see [Lazar et al. 2023](https://doi.org/10.1093/mnras/stad224)).

## Key Features & Pipeline Architecture

1. **Multi-Scale Patch Extraction & 2D Fourier Power Spectra:** 
   Extracts multi-band sub-patches across each galaxy cutout and computes radially binned 2D Fast Fourier Transform (FFT) power spectra weighted by dual spatial-frequency Gaussian kernels, alongside local colour and structural gradients.
2. **Global Structural & Lensing Vector:** 
   Complements local patch textures with a 10-parameter galaxy-wide structural vector: Concentration ($C$), Asymmetry ($A$), $M_{20}$, radially binned $m=2$ Fourier modes ($m_{2,\text{in}}, m_{2,\text{out}}$), boxiness/diskiness ($a_4$), axis ratio ($b/a$), Centroid Shift ($D_0$), Ring Index ($R_{\text{I}}$), and an Inner/Outer Colour Gradient Index. The band these parameters are measured on is set with `morphology_band` (default: the first band of `selected_bands_ml`).
3. **Morphological Codebook Generation:** 
   Compresses millions to billions of extracted sub-patches into a discrete visual codebook (up to 500,000 `MiniBatchKMeans`-style nodes, then `nr_hac_clusters` visual words via **Hierarchical Agglomerative Clustering (HAC)**).
4. **TF-IDF Weighting & Automated SVD Knee Detection:** 
   Transforms galaxy patch-frequency histograms via sublinear TF-IDF weighting and $L_2$ normalization, then automatically determines the intrinsic structural noise floor using `TruncatedSVD` variance knee-finding.
5. **Automated Silhouette-Score Sweep:** 
   Executes an automated Silhouette-score optimization sweep across K-Means clusterings to partition galaxies into an optimal number (~150–500) of high-purity morphological micro-clusters.

---

## Input Data Format

The pipeline accepts the following inputs:
- **Galaxy Cutout Images (`.npy` format):** Stacked 3D NumPy arrays representing multi-band postage-stamp cutouts of galaxies. These arrays must contain **only the flux of the objects (with background noise removed/masked to nan values)**. The array structure consists of a series of 2D image arrays ordered strictly from the band at the **shortest wavelength to the longest wavelength** (e.g., `['VIS', 'Y', 'J', 'H']` or `[u, g, r, i, z, y]`).
   - *Directory Structure:* Cutout files should be organized within the data directory under subdirectories named after their tile indices following the convention `path_data_dir/tile_<tile_index>/<object_id>.npy`). Alternatively, a flat folder structure (`path_data_dir/<object_id>.npy`) is supported if `tile_col = None` is configured.
- **Source Catalogues (`.npz` or `.csv` format):** Pre-selection metadata tables containing object IDs, photometric/spectroscopic redshifts ($z$), stellar masses ($M_\star$), quality flags and, for `mode = "train_and_predict"`, the Right Ascension in degrees (`ra_col`). Every 1-D array stored in an `.npz` file is read as a column.
   - *Single or multiple catalogues:* `catalog_path` in `ml_script.py` can be
     - one `.npz` (or `.csv`) file: `'/path/to/catalogue.npz'`
     - a list of `.npz` files: `['/path/to/cat_a.npz', '/path/to/cat_b.npz']`
     - a glob pattern: `'/path/to/catalogues/DR1_*.npz'`
     - a directory (every `.npz` inside it): `'/path/to/catalogues/'`

     Files are read and filtered one at a time, so only one full catalogue is in memory at once. With several files, a galaxy that appears in more than one file (e.g. overlapping tiles) is kept once. Several files must all be `.npz`.

---

## Repository Structure & Quick Start

- `ml_script.py` — Master execution script that configures runtime options (including custom band selection for ML feature extraction, RGB montages, and monochrome bands, as well as automatic core resource allocation) and runs the end-to-end UML pipeline.
- `gal_clustering/` — The pipeline package. `run_classify` (in `__init__.py`) runs the stages; the stage modules live in `gal_clustering/code/` (`patch_extr.py`, `create_initial_features.py`, `create_kmeans_batch_model.py`, `create_agg_model.py`, `create_final_features.py`, `create_kmeans_model.py`, `image_montage.py`), together with `catalogue_io.py` (single/multi-catalogue input) and `predict_batches.py` (RA-batched prediction). `memory_monitor.py` provides the optional RAM logging.
- `gal_clustering/code/deblend_objects.py` — Pre-processing utility script to clean, deblend, and isolate galaxy cutouts by removing background noise and centering objects into square arrays.
- `examples/` — Contains representative visual montages of morphological micro-clusters generated autonomously by the algorithm on **HSC-SSP (LSST-like)** and **Euclid** imaging. Each montage displays representative galaxies ranked by their Euclidean distance to the cluster centroid in feature space.

### Running the Pipeline

1. **Clone the repository:**

       git clone https://github.com/Ilin01/Unsupervised-ML-algorithm-for-galaxy-classification.git
       cd Unsupervised-ML-algorithm-for-galaxy-classification

2. **Install dependencies:**
   Ensure you have a standard scientific Python environment (`numpy`, `scipy`, `scikit-learn`, `astropy`, `pandas`, `matplotlib`, `sep`).

3. **Execute the main pipeline:**
   Configure your input paths, selected bands, and catalogue columns inside `ml_script.py` and run:

       python ml_script.py

   On a cluster, run it inside a batch job (e.g. Slurm), not on a login/head node.

### Band settings

All band names refer to entries of `available_bands` (the order of the bands in each `.npy` cutout, shortest to longest wavelength):

| Setting | Used for |
|---|---|
| `selected_bands_ml` | Bands whose patch power spectra form the ML features (at least 2). |
| `morphology_band` | Band on which the 10 global morphology parameters are measured: centroid, radii, $C$, $A$, $M_{20}$, $D_0$, $R_I$, $m_2$ modes, $a_4$, $b/a$. Any band of `available_bands`, also one not in `selected_bands_ml`. `None` = the first band of `selected_bands_ml` (the previous behaviour). The colour-gradient parameter always compares the reddest selected band inside $r_{50}$ with the bluest selected band in the annulus between $r_{50}$ and $r_{80}$, using radii measured on `morphology_band`. |
| `bands_rgb_imaging` | The 3 bands of the RGB montages (red, green, blue). |
| `monochrome_band` | The band of the monochrome montages. |

Changing `morphology_band` changes the patch features, so patches are re-extracted and the model is retrained on the next run; an existing `predictions/` folder made with another band is refused.

---

## Run Modes

Set `mode` in `ml_script.py`:

| Setting | `mode = "full"` (default) | `mode = "train_and_predict"` |
|---|---|---|
| Galaxies used for fitting | every selected galaxy | a random sample of `train_subset_size` galaxies drawn from **all** selected galaxies of **all** input catalogues (`subset_seed`, default `42`) |
| Galaxies labelled | every selected galaxy | every selected galaxy (training sample included), in RA batches |
| Outputs | see [Outputs](#outputs) | see [Outputs](#outputs) |
| Montages | all clusters | for the training sample, if `train_montages = True` |

### `mode = "train_and_predict"`

1. **Training.** The selected galaxies of every catalogue are indexed (only ID, tile, RA and cut columns are read). `train_subset_size` of them (must be > 500) are drawn at random with `subset_seed`, and Stages 1–6 run on that sample exactly as in `full` mode. All fitted parameters (PCA projection, standardisation, K-Means codebook nodes, HAC word labels, TF-IDF weights, SVD components, final K-Means model and silhouette centroids) are saved in `fitted_model/`. A `TRAINING_DONE.json` marker records the settings and training IDs; rerunning with the same settings reuses the fitted model instead of training again.
2. **RA-batched prediction.** All selected galaxies (training galaxies included) are sorted by `ra_col` and labelled in RA slices of `ra_step_deg` degrees (`[low, high)`, the last slice closed). Empty slices are skipped, and slices with more than `max_batch_galaxies` galaxies are split into parts. Each batch is processed in a temporary `_work_*` folder that is deleted afterwards, so disk and memory use stay bounded by the batch size.
3. **Outputs.** Two files per RA batch in `predictions/` plus a manifest; see [Outputs](#outputs). Batches whose two files both exist are skipped when the run is restarted; `PREDICTION_PLAN.json` makes sure a restart uses the same fitted model and batch layout.

Relevant settings:

```python
ra_col = 'right_ascension'      # RA column of the catalogue(s), in degrees
mode = 'full'                   # or 'train_and_predict'
train_subset_size = 1_000_000   # galaxies in the training sample
subset_seed = 42                # seed of the training sample
ra_step_deg = 10.0              # width of each RA slice (degrees)
max_batch_galaxies = 500_000    # larger RA slices are split into parts
train_montages = True           # montages for the training sample
```

---

## Outputs

Everything is written into `path_model_dir` (by default `<path_main_dir>/model_<run_number>/`); `<run>` below is `run_number`.

### `mode = "full"`

```
model_<run>/
├── final_morph_clust<run>.npz            # main result: catalogue + cluster label per galaxy
├── id_label_featureVect_model_<run>.npz  # labels + feature vector per galaxy
├── silhouette_curve_model_<run>.png      # silhouette score vs. number of clusters (Stage 6 sweep)
├── montage_<run>_rgb/                    # Stage 7 montages, one PNG per cluster in each folder
├── montage_<run>_mono/
├── montage_<run>_unsharp_large/
├── montage_<run>_unsharp_small/
└── patches/                              # Stage 1 patch features (intermediate, see below)
```

| File | Contents |
|---|---|
| `final_morph_clust<run>.npz` | One entry per clustered galaxy: `object_id`, `labels` (final cluster, int), `silhouette_score` (per-galaxy, float32) and **every 1-D column of the input catalogue(s)** for that galaxy. Compressed. |
| `id_label_featureVect_model_<run>.npz` | `object_id`, `labels`, `silhouette_score` and `features`: the dense float32 TF-IDF bag-of-visual-words vector of each galaxy, shape `(n_galaxies, nr_hac_clusters)`, rows sorted by `object_id`. About `4 × nr_hac_clusters` bytes per galaxy (≈ 16.5 GB for 1.37 M galaxies with 3000 words). |
| `silhouette_curve_model_<run>.png` | Silhouette score of every `k` in the sweep (150–500, step 10) and the chosen `k`. |
| `montage_<run>_<style>/cluster_<label>_<style>.png` | For every cluster, a grid of its galaxies in four styles: `rgb` (Lupton RGB of `bands_rgb_imaging`), `mono` (`monochrome_band`), `unsharp_large` and `unsharp_small` (unsharp-masked RGB). Clusters with ≥ 30 members show the 10 highest-silhouette, 10 random (seeded) middle and 10 lowest-silhouette galaxies; smaller clusters show all members. |
| `patches/` | `samples_chunk_*.npy` (patch features), `samples_object_id_chunk_*.npy` (galaxy of each patch) and `PATCH_EXTRACTION_DONE.json`. Kept so an interrupted run can restart without re-extracting patches; it can be large and may be deleted once the run has finished. |

The intermediate files `FINAL_FEATURE_VECT.npy` and `FINAL_OBJECT_IDS.npy` written by Stage 5 are **deleted automatically** at the end of Stage 6, once both final `.npz` files are saved (their contents are in `id_label_featureVect_model_<run>.npz`).

### `mode = "train_and_predict"`

```
model_<run>/
├── final_morph_clust<run>.npz            # as in full mode, for the TRAINING SAMPLE only
├── id_label_featureVect_model_<run>.npz  # as in full mode, for the TRAINING SAMPLE only
├── silhouette_curve_model_<run>.png
├── montage_<run>_*/                      # training sample, only if train_montages = True
├── patches/                              # training-sample patches (intermediate)
├── fitted_model/                         # everything needed to label new galaxies
│   ├── stage2_pca.npz                    # PCA projection + standardisation
│   ├── stage3_codebook.npz               # codebook nodes + re-standardisation
│   ├── stage4_words.npz                  # visual word of every node
│   ├── stage5_tfidf.npz                  # IDF weights
│   ├── stage6_svd_kmeans.npz             # SVD components, cluster centres, silhouette centroids, k
│   ├── stage6_kmeans.joblib              # fitted final K-Means
│   └── TRAINING_DONE.json                # settings + training-ID hash (training is reused on rerun)
└── predictions/                          # labels for ALL selected galaxies, one pair of files per RA batch
    ├── predictions_model_<run>_batch<SSSS>_part<PPP>_RA_<low>_to_<high>.npz   # labels + all catalogue columns
    ├── id_label_featureVect_model_<run>_batch<SSSS>_part<PPP>_RA_<low>_to_<high>.npz
    ├── ...
    ├── predictions_manifest_model_<run>.csv
    └── PREDICTION_PLAN.json
```

`<SSSS>` is the RA slice number, `<PPP>` the part number within the slice (slices larger than `max_batch_galaxies` are split), and `<low>`/`<high>` the slice edges in degrees. Galaxies without a finite RA go into `predictions_model_<run>_RA_nonfinite_part<PPP>.npz` (and the matching `id_label_featureVect` file).

| File in `predictions/` | Contents |
|---|---|
| `predictions_model_<run>_batch…npz` | `object_id`, `labels`, `silhouette_score`, `RA` (copy of `ra_col`), `catalog_file` (position of the input catalogue file in the sorted file list), `catalog_row` (row in that file), `tile_index`, followed by **every column of the input catalogue** for the same galaxies, multi-dimensional ones included (e.g. `(n, 2)` 68 % intervals). A catalogue column whose name clashes with one of the first seven keys is stored as `catalogue_<name>`. With several catalogue files, a column missing from some of them is filled with NaN (numeric) or None. |
| `id_label_featureVect_model_<run>_batch…npz` | `object_id`, `labels`, `silhouette_score` and `features`, with the same keys, dtypes and row order as `id_label_featureVect_model_<run>.npz` in full mode. For training galaxies the feature rows are identical to those in the training file. ≈ 6 GB for a batch of 500,000 galaxies with 3000 words. |
| `predictions_manifest_model_<run>.csv` | One row per batch: RA range, slice/part, number of galaxies requested and labelled, galaxies dropped for non-finite patch features, and both file names. |
| `PREDICTION_PLAN.json` | Fitted-model fingerprint, batch layout and file format; a restart with a different model, layout or format is refused (move or delete the old `predictions/` folder first). |

The batch files are never concatenated. Temporary `_work_*` folders (per-batch patches) are deleted after each batch. Galaxies with no usable patches, or with non-finite patch features, are not in the batch files (the count is in the manifest).

To load, e.g., all predicted labels:

```python
import glob, numpy as np, pandas as pd
parts = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob('model_<run>/predictions/predictions_model_*.npz'))]
labels = pd.concat([pd.DataFrame(p) for p in parts], ignore_index=True)
```

---

## Threads, Memory and Resources

### BLAS / OpenMP threads

`ml_script.py` (and `gal_clustering/__init__.py`, if the package is imported on its own) sets, **before** NumPy/SciPy/scikit-learn are imported:

```python
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OPENBLAS_VERBOSE", "0")
```

On many-core nodes (e.g. 256 cores), OpenBLAS and the OpenMP pools inside scikit-learn would otherwise start one thread per core, more than OpenBLAS was compiled for. This crashed Stage 6 (`MiniBatchKMeans` / silhouette sweep) with `BLAS : Bad memory unallocation!` / `double free or corruption`. For the same reason, the per-galaxy silhouette now calls `pairwise_distances(..., n_jobs=None)` instead of `n_jobs=-1` (which started one BLAS-calling thread per core). Results are unchanged apart from float32 rounding (~1e-7 in silhouette values).

Because `setdefault` is used, values exported before Python starts take precedence. To use more threads for the final K-Means and SVD, export them in the job script, keeping them at **64 or fewer**:

```bash
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
```

The number of worker processes for patch extraction is set by `CPUs`; `montage_max_workers` caps the montage workers (Stage 7).

### Measuring RAM

Set `measure_ram = True` to log memory after every stage (and every prediction batch), with a summary table at the end. A background thread samples memory every 0.5 s, so short peaks between stages are caught. Columns:

- **Main RSS** — resident memory of the main Python process.
- **Total RSS** — main process plus all worker processes. Workers created by `fork` share pages with the parent, so this **over-counts** while workers are running.
- **Total PSS** — like Total RSS, but shared pages are split between the processes that share them. This is the best estimate of the real memory used by multi-worker stages (patch extraction, montages).
- **Cgroup use** — what the job's cgroup (e.g. the Slurm allocation) charges, which also includes the **page cache** of files read and written (cutouts, `.npy` patch chunks, feature matrices). On large runs this can be far above PSS without being a problem: the kernel frees page cache under pressure. On small runs it is usually close to RSS.

Practical guidance:

- Request memory from the **Total PSS** / **Main RSS** peaks, plus a margin (≈20–30 %), not from Total RSS or cgroup use.
- `sacct`'s `MaxRSS` is sampled (every 30 s by default) and sums RSS over processes, so it can miss short peaks and over-count forked workers.
- With `measure_ram = False` (default) nothing is measured and there is no extra thread.
- The largest in-memory arrays are the patch feature matrix (Stages 2–4, scales with the number of patches) and the TF-IDF / SVD stage (Stage 6). `FINAL_FEATURE_VECT.npy` is memory-mapped rather than loaded; it and `FINAL_OBJECT_IDS.npy` are deleted at the end of Stage 6, once `id_label_featureVect_model_<run>.npz` (which holds the same features and IDs) and `final_morph_clust<run>.npz` are saved. For catalogues of millions of galaxies, `mode = "train_and_predict"` keeps memory bounded by `train_subset_size` and `max_batch_galaxies`.

---

## Citations & References

If you use or adapt this software for your research, please cite the following papers:

- **Lazar, I., et al. (2023)**, *MNRAS*, 520, 2109 — [Relaxed blue ellipticals: accretion-driven stellar growth is a key evolutionary channel for low mass elliptical galaxies](https://doi.org/10.1093/mnras/stad224)
- **Martin, G., et al. (2020)**, *MNRAS*, 491, 1408 — [Galaxy morphological classification in deep-wide surveys via unsupervised machine learning](https://doi.org/10.1093/mnras/stz3006)
- **Hocking, A., et al. (2018)**, *MNRAS*, 473, 1108 — [An automatic taxonomy of galaxy morphology using unsupervised machine learning](https://doi.org/10.1093/mnras/stx2351)

---

## Contact

**Dr. Ilin Lazar**  
GitHub: [@Ilin01](https://github.com/Ilin01)
