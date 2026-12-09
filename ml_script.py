"""
Example driver script for the unsupervised galaxy-morphology clustering pipeline.

This script only holds configuration: paths, hyperparameters, band choices and
catalogue selection cuts. All of the actual work is done by
``gal_clustering.run_classify``, which runs these stages in order:

    1. Load the object catalogue and apply quality / stellar-mass / redshift cuts.
    2. Cut every galaxy image into small square patches and describe each patch
       by its radially averaged 2D Fourier power spectrum (per band), plus a set
       of global morphology measurements of the whole galaxy.
    3. Standardise the patch features and reduce them with PCA.
    4. Compress the (very large) set of patches into a codebook of 50,000
       Mini-Batch K-Means centroids ("nodes").
    5. Group those nodes into ``nr_hac_clusters`` "visual words" with
       hierarchical agglomerative clustering (HAC), and label every patch by
       the word of its nearest node.
    6. Describe every galaxy as a TF-IDF-weighted histogram of its patch words
       (a "bag of visual words").
    7. Cluster the galaxies with K-Means, choosing the number of clusters from
       a silhouette-score sweep.
    8. Produce image montages (RGB, monochrome, unsharp-masked) for every
       final cluster so the results can be inspected by eye.

Edit the values below and run:  python ml_script.py
"""
import os

# --- BLAS / OpenMP thread caps (must come before numpy/scipy/sklearn are imported) ---
# On many-core nodes (e.g. 256 cores) OpenBLAS and the OpenMP pools inside
# scikit-learn otherwise start one thread per core. That is more than the
# thread count OpenBLAS was compiled for, which crashes Stage 6 with
# "BLAS : Bad memory unallocation!" / "double free or corruption".
# setdefault: a value exported in the Slurm job script takes precedence.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OPENBLAS_VERBOSE", "0")
del _var

from gal_clustering import run_classify

import numpy as np


# Model / run identifier. Used to name the output directory (model_<run_number>)
# and to tag log messages and output files, so several runs can coexist.
run_number = '55'

# Paths to main, model, and cutout directories
path_main_dir = '/path/to/output_dir/'
# All outputs of this run (patches, feature vectors, plots, montages) go here.
path_model_dir = os.path.join(path_main_dir, f'model_{run_number}/')

# Directory holding the image cutouts. Each object is one .npy file containing a
# stacked array of shape (n_bands, height, width). Files are looked up either as
# <path_data_dir>/tile_<tile_index>/<object_id>.npy or <path_data_dir>/<object_id>.npy.
path_data_dir = '/path/to/cutouts/'

# Pipeline hyperparameters
patch_size = 4          # Half-width of patch in pixels (patches are 2*patch_size x 2*patch_size)
patch_step = 4          # Step size between patches in pixels (patch_step < 2*patch_size => overlapping patches)
radial_width = 1        # Radial bin width for 2D FFT power spectrum
nr_hac_clusters = 3000  # Number of HAC codebook clusters (size of the "visual word" vocabulary)
CPUs = None             # Number of CPU cores to use (Set to None or 'all' to use all available cores)
montage_max_workers = 24  # Upper limit on worker processes while drawing the montages (Stage 7)
measure_ram = True     # True: log RAM of the main process + workers after each stage, with a summary table at the end

# --- Band & Imaging Configuration ---
# All bands present in the .npy file stacked array (ordered from shortest to longest wavelength)
available_bands = ['VIS', 'Y', 'J', 'H']

# Specific subset of bands you want the ML model to ingest and extract patches from (must be >= 2)
selected_bands_ml = ['VIS', 'Y', 'J','H']

# 3 bands chosen for the RGB Lupton montage (must be exactly 3 from available_bands ordered from the longest to shortest wavelengths)
# i.e. the first band is shown as red, the second as green and the third as blue.
bands_rgb_imaging = ['H', 'J', 'Y']

# Specific band chosen for the monochrome image montage
monochrome_band = 'VIS'

# Band on which the 10 global morphology parameters (C, A, M20, b/a, ...) are measured.
# Any band of available_bands; None = the first band of selected_bands_ml (the default).
# The colour-gradient parameter always compares the reddest and bluest selected bands.
morphology_band = 'VIS'
# ------------------------------------

# Input catalogue(s). Any of:
#   - one .npz (or .csv) file:        '/path/cat.npz'
#   - several .npz files:             ['/path/cat_a.npz', '/path/cat_b.npz']
#   - a glob pattern:                 '/path/cats/DR1_*.npz'
#   - a directory (all .npz inside):  '/path/cats/'
# Files are read and filtered one at a time; with several files, a galaxy that
# appears in more than one file is kept once.
catalog_path = '/path/to/catalogue.npz'

# Catalogue column definitions
id_col = 'object_id'                        # The ID column (must match the .npy file names)
tile_col = 'tile_index'                     # Set to None if cutouts are in a flat folder
mass_col = 'phz_pp_median_stellarmass'      # The stellar mass column name
z_col = 'phz_pp_median_redshift'            # The redshift column name
quality_flag_col = 'flag_resolved'          # The quality flag column name ( Set to None if your catalogue does not contain a quality/star-galaxy flag)
quality_flag_val = 'yes'                    # The value of the quality flag column name (rows with any other value are dropped)
ra_col = 'right_ascension'                   # The Right Ascension column (degrees); only used by mode = 'train_and_predict'

# Physical parameter selection cuts (set any bound to None to disable)
# Mass cuts are inclusive on both ends; the redshift cut is z_min <= z < z_max.
mass_min = 10.5
mass_max = None
z_min = 0.0
z_max = 0.5

# --- Run mode ---
# 'full'              : cluster every selected galaxy (Stages 0-7), as before.
# 'train_and_predict' : fit the model on a random sample of `train_subset_size`
#                       galaxies drawn from ALL selected galaxies of all catalogue
#                       files, save it in <path_model_dir>/fitted_model/, then
#                       label every selected galaxy in RA batches, one output file
#                       per batch in <path_model_dir>/predictions/.
# 'refine'            : after a finished 'full' or 'train_and_predict' run of the same
#                       run_number, re-cluster the galaxies of the clusters listed in
#                       refine_clusters (blended / interacting ones) on new image
#                       measurements, separating star blends, galaxy pairs and
#                       interacting systems -> final_morph_clust<run>_refined.npz.
#                       Stages 1-8 are not repeated.
mode = 'full'
train_subset_size = 1_000_000   # train_and_predict: galaxies in the training sample (must be > 500)
subset_seed = 42                # train_and_predict: seed of the training sample
ra_step_deg = 10.0              # train_and_predict: width of each RA slice in degrees
max_batch_galaxies = 500_000    # train_and_predict: larger RA slices are split into parts of at most this many galaxies
train_montages = True           # train_and_predict: also draw Stage 7 montages for the training sample

# --- Refinement (mode = 'refine') ---
refine_clusters = []            # labels of the clusters to refine, e.g. [85, 87, 88]
refine_train_size = 200_000     # train_and_predict runs: marked galaxies used to fit the refinement (seed: subset_seed);
                                # the fitted model then labels all marked galaxies. Ignored for 'full' runs (all are used).
refine_k_level1 = (5, 30)       # numbers of groups tried at level 1 (star blends); >= 5 lets saturated stars form their own groups
refine_k_level2 = (5, 30)       # numbers of groups tried at level 2 (pairs / interactions)

# Run classification pipeline
# (The __main__ guard is required because the pipeline uses multiprocessing:
# worker processes re-import this module and must not start the pipeline again.)
if __name__ == '__main__':
    run_classify(
        path_model_dir=path_model_dir,
        path_data_dir=path_data_dir,
        catalog_path=catalog_path,
        available_bands=available_bands,
        selected_bands_ml=selected_bands_ml,
        bands_rgb_imaging=bands_rgb_imaging,
        monochrome_band=monochrome_band,
        morphology_band=morphology_band,
        threads=CPUs,
        run_number=run_number,
        patch_size=patch_size,
        nr_hac_clusters=nr_hac_clusters,
        radial_width=radial_width,
        patch_step=patch_step,
        id_col=id_col,
        tile_col=tile_col,
        mass_col=mass_col,
        z_col=z_col,
        quality_flag_col=quality_flag_col,
        quality_flag_val=quality_flag_val,
        mass_min=mass_min,
        mass_max=mass_max,
        z_min=z_min,
        z_max=z_max,
        montage_max_workers=montage_max_workers,
        measure_ram=measure_ram,
        mode=mode,
        ra_col=ra_col,
        train_subset_size=train_subset_size,
        subset_seed=subset_seed,
        ra_step_deg=ra_step_deg,
        max_batch_galaxies=max_batch_galaxies,
        train_montages=train_montages,
        refine_clusters=refine_clusters,
        refine_train_size=refine_train_size,
        refine_k_level1=refine_k_level1,
        refine_k_level2=refine_k_level2
    )