"""
gal_clustering: unsupervised morphological classification of galaxies.

The package exposes two public functions:

- ``load_and_filter_catalog`` - read one .csv/.npz catalogue or several .npz
  catalogues and apply quality-flag, stellar-mass and redshift cuts.
- ``run_classify`` - run the full pipeline (patch extraction -> PCA ->
  K-Means codebook -> HAC visual words -> TF-IDF bag-of-words per galaxy ->
  final K-Means clustering -> image montages), either on every selected galaxy
  (``mode='full'``) or on a random training sample followed by RA-batched
  prediction for all selected galaxies (``mode='train_and_predict'``).

The individual pipeline stages live as plain modules in the ``code/``
sub-directory, which is added to ``sys.path`` below so they can import each
other by bare module name (e.g. ``from create_initial_features import ...``).

Reading guide
-------------
Start with ``run_classify`` below: it calls one module per stage.

    code/catalogue_io.py              Stage 0  read catalogue(s), apply cuts
    code/patch_extr.py                Stage 1  cutout -> patch power spectra + 10 global parameters
    code/create_initial_features.py   Stage 2  load patches, standardise, PCA (95% variance)
    code/create_kmeans_batch_model.py Stage 3  mini-batch K-Means codebook of patches ("nodes")
    code/create_agg_model.py          Stage 4  Ward HAC of nodes -> visual words; word per patch
    code/create_final_features.py     Stage 5  TF-IDF bag of visual words per galaxy
    code/create_kmeans_model.py       Stage 6  SVD, L2 norm, silhouette sweep, final K-Means
    code/image_montage.py             Stage 7  per-cluster image montages
    code/predict_batches.py           Stage 8  (train_and_predict) label all galaxies in RA batches
    code/refine_blends.py             Stage 9  (refine) sort marked clusters into star blends / pairs / interacting / singles
    code/refine_measure.py                     image measurements and empirical PSF for Stage 9
    memory_monitor.py                 optional RAM logging (measure_ram=True)
    code/deblend_objects.py           stand-alone cutout cleaning tool, not called here

Each stage module begins with a docstring that explains its method, inputs and
outputs. Every stage keeps a single row order for patches (``samples_ids``) and
galaxies (sorted object ids), so arrays from one stage line up with the next.
"""
import os

# Cap BLAS / OpenMP threads before numpy, scipy or sklearn are first imported
# (this only has an effect when the package is imported without ml_script.py,
# which sets the same defaults). Values already in the environment win.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OPENBLAS_VERBOSE", "0")
del _var

import contextlib
import hashlib
import json
import sys
import time
import warnings
import numpy as np
import pandas as pd
import gc

# Make the stage modules in gal_clustering/code importable by bare name.
path = os.path.abspath(__file__)
code_path = os.path.dirname(path)
sys.path.insert(1, os.path.join(code_path, 'code'))

# Silence library warnings (sklearn/pandas deprecations etc.) to keep the long
# pipeline logs readable. Note that the second filter silences *all* warnings.
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=Warning)

# Pipeline stages, in the order they are run by run_classify().
from patch_extr import patch_extractionn                  # 1. image -> patch power-spectrum features
from create_initial_features import create_vect           # 2. load patches, standardise, PCA
from create_kmeans_batch_model import optimized_model     # 3. Mini-Batch K-Means codebook of patches
from create_agg_model import agg_model                    # 4. HAC of codebook nodes -> visual words
from create_final_features import final_features          # 5. TF-IDF bag of visual words per object
from create_kmeans_model import kmeans_model              # 6. final K-Means clustering of objects
from image_montage import image_montage                   # 7. per-cluster image montages
from catalogue_io import (load_and_filter_catalog,         # catalogue input (one or many files)
                          build_catalogue_index, sample_training_rows, materialize_rows)
from predict_batches import predict_in_ra_batches          # RA-batched prediction
from refine_blends import run_refine                       # mode='refine': blend / interaction classes


def _format_duration(seconds):
    """Format elapsed seconds as human-readable HMS + total seconds."""
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}h {minutes:02d}m {secs:05.2f}s ({seconds:.2f}s)"


def run_classify(path_model_dir=None, path_data_dir=None, catalog_path=None,
                 available_bands=None, selected_bands_ml=None, bands_rgb_imaging=None,
                 monochrome_band=None, threads=None, run_number=1, patch_size=8,
                 nr_hac_clusters=None, radial_width=1, patch_step=8, id_col='object_id',
                 tile_col='tile_index', mass_col=None, z_col=None, quality_flag_col=None,
                 quality_flag_val=None, mass_min=None, mass_max=None, z_min=None, z_max=None,
                 montage_max_workers=24, measure_ram=False, mode='full', ra_col='RA',
                 train_subset_size=None, subset_seed=42, ra_step_deg=10.0,
                 max_batch_galaxies=500_000, train_montages=True, morphology_band=None,
                 refine_clusters=None, refine_psf_path=None, refine_thresholds=None):
    """Run the unsupervised galaxy-classification pipeline.

    ``catalog_path`` may be one .csv/.npz file, a list/tuple of .npz files, a
    glob pattern or a directory of .npz files.

    ``mode='full'`` clusters every selected galaxy (Stages 0-7) and returns the
    merged catalogue with the cluster labels.

    ``mode='train_and_predict'`` fits the model (Stages 1-6, plus Stage 7 if
    ``train_montages``) on ``train_subset_size`` galaxies drawn at random
    (``subset_seed``) from all selected galaxies of all files, saves the fitted
    model in ``<path_model_dir>/fitted_model/``, then labels every selected
    galaxy in RA batches (column ``ra_col``, slices of ``ra_step_deg`` degrees,
    at most ``max_batch_galaxies`` per batch), one output file per batch in
    ``<path_model_dir>/predictions/``. It returns the training catalogue with
    labels, or ``None`` if a finished training run was reused.

    ``mode='refine'`` runs only the refinement step on a finished run in
    ``path_model_dir`` (made with 'full' or 'train_and_predict'): the galaxies
    of the clusters listed in ``refine_clusters`` are measured again and sorted
    into nine classes (interacting, interacting_single, galaxy_blend, single,
    each also as <class>_with_star when a star is blended in, or when the
    central object is itself a star (galaxy_blend_with_star); in_star_halo
    when the galaxy lies inside a bright star's halo) by fixed rules, written to
    ``final_morph_clust<run>_refined.npz`` (see ``code/refine_blends.py``).
    ``refine_psf_path`` optionally gives your own PSF file (FITS, one image
    extension per band named by EXTNAME, or a cube; or the
    refined_psf_model_<run>.npz of an earlier refine run) instead of building
    the PSF from the cutouts. Without it, if the cutouts hold too few PSF stars
    (e.g. dwarfs), the default Euclid DR1 PSF in gal_clustering/data/ is used.
    ``refine_thresholds`` optionally overrides the class thresholds, a dict
    with any of 'disturb_shape' (0.06), 'disturb_nsigma' (3), 'disturb_light'
    (0.20), 'disturb_tidal' (0.005) and 'halo_reach' (-2.5); changing them
    reuses the measurements and only redoes the classes and montages.

    ``morphology_band`` is the band (one of ``available_bands``) on which the
    10 global morphology parameters are measured. ``None`` (default) uses the
    first entry of ``selected_bands_ml``, as before.

    If ``measure_ram`` is True, the memory of the main process and its workers is
    sampled in the background, logged after every stage (and prediction batch)
    and summarised at the end (see ``memory_monitor``). It does not affect results.
    """

    # ---- Validate the required arguments ---------------------------------
    if path_model_dir is None:
        raise ValueError('path_model_dir must be specified')
    if path_data_dir is None:
        raise ValueError('path_data_dir must be specified')
    if available_bands is None or selected_bands_ml is None:
        raise ValueError('available_bands and selected_bands_ml must be specified')
    if bands_rgb_imaging is None or len(bands_rgb_imaging) != 3:
        raise ValueError('bands_rgb_imaging must specify exactly 3 bands.')
    if monochrome_band is None:
        raise ValueError('monochrome_band must be specified.')

    # Validate selected ML bands
    for b in selected_bands_ml:
        if b not in available_bands:
            raise ValueError(f"Selected ML band '{b}' not found in available_bands ({available_bands})")
    if len(selected_bands_ml) < 2:
        raise ValueError("At least 2 bands must be selected for ML feature extraction to compute color gradients.")

    # Validate RGB and Monochrome bands
    for b in bands_rgb_imaging:
        if b not in available_bands:
            raise ValueError(f"RGB band '{b}' not found in available_bands.")
    if monochrome_band not in available_bands:
        raise ValueError(f"Monochrome band '{monochrome_band}' not found in available_bands.")
    if morphology_band is not None and morphology_band not in available_bands:
        raise ValueError(f"Morphology band '{morphology_band}' not found in available_bands ({available_bands}).")

    # Validate the run mode
    if mode not in ('full', 'train_and_predict', 'refine'):
        raise ValueError(f"mode must be 'full', 'train_and_predict' or 'refine', not {mode!r}.")
    if mode == 'refine':
        if not refine_clusters:
            raise ValueError("mode='refine' needs refine_clusters: the cluster labels to refine.")
        if refine_psf_path is not None and not os.path.isfile(refine_psf_path):
            raise FileNotFoundError(f"refine_psf_path does not exist: {refine_psf_path}")
        if refine_thresholds is not None:
            if not isinstance(refine_thresholds, dict):
                raise ValueError("refine_thresholds must be a dict, e.g. {'disturb_shape': 0.06}.")
            from refine_blends import thresholds as _check_thresholds
            _check_thresholds(refine_thresholds)       # fail now, not after Stage 9 starts
    if mode == 'train_and_predict':
        if ra_col is None:
            raise ValueError("ra_col must be set for mode='train_and_predict'.")
        if not ra_step_deg or ra_step_deg <= 0:
            raise ValueError('ra_step_deg must be a positive number of degrees.')
        if max_batch_galaxies is not None and int(max_batch_galaxies) < 1:
            raise ValueError('max_batch_galaxies must be at least 1 (or None for no limit).')
        # The Stage 6 silhouette sweep fits up to 500 clusters.
        if train_subset_size is not None and int(train_subset_size) <= 500:
            raise ValueError('train_subset_size must be larger than 500 (Stage 6 tries up to 500 clusters).')

    # Map band names to array indices (position along axis 0 of each .npy cutout)
    ml_band_indices = [available_bands.index(b) for b in selected_bands_ml]
    rgb_band_indices = [available_bands.index(b) for b in bands_rgb_imaging]
    mono_band_index = available_bands.index(monochrome_band)
    # Band for the 10 global morphology parameters (default: first selected ML band).
    morph_band_index = available_bands.index(morphology_band if morphology_band is not None
                                             else selected_bands_ml[0])
    print(f'Global morphology parameters measured on band: {available_bands[morph_band_index]}')

    # Resolve CPU count
    if threads is None or threads == 0 or threads == 'all':
        threads = os.cpu_count() or 1
    else:
        threads = int(threads)

    # The patch extractor calls the half-width "window".
    window_size = patch_size
    stage_times = []
    pipeline_start = time.perf_counter()

    cuts = dict(id_col=id_col, tile_col=tile_col, mass_col=mass_col, z_col=z_col,
                quality_flag_col=quality_flag_col, quality_flag_val=quality_flag_val,
                mass_min=mass_min, mass_max=mass_max, z_min=z_min, z_max=z_max)

    # Memory logging is loaded and started only on request. The `with` block
    # stops its thread even if a stage fails.
    if measure_ram:
        from .memory_monitor import MemoryMonitor
        monitor = MemoryMonitor(run_number)
    else:
        monitor = contextlib.nullcontext()

    with monitor as mem:

        @contextlib.contextmanager
        def stage(name):
            """Time one stage (and record its memory if measure_ram is on)."""
            if mem:
                mem.begin(name)
            t0 = time.perf_counter()
            yield
            stage_times.append((name, time.perf_counter() - t0))
            if mem:
                mem.end()

        def run_stages(catalogue_box, fitted_dir, make_montages):
            """Stages 1-7 on the catalogue in the one-item list ``catalogue_box``.
            The list is emptied, so the catalogue can be freed before Stage 7.
            With ``fitted_dir`` set, the fitted model is also saved there."""
            object_catalogue = catalogue_box.pop()
            def fitted(name):
                return os.path.join(fitted_dir, name) if fitted_dir else None

            # ---- Stage 1: patch extraction (parallel, resumable) ------------------
            with stage("Stage 1: Patch Extraction"):
                print(f'model {run_number}: THE PATCH EXTRACTION IS PROCESSING ({len(object_catalogue)} objects using {threads} cores)')
                extracted = patch_extractionn(
                    path_model_dir=path_model_dir,
                    threads=threads,
                    window_size=window_size,
                    radial_width=radial_width,
                    patch_step=patch_step,
                    object_catalogue=object_catalogue,
                    path_data_dir=path_data_dir,
                    ml_band_indices=ml_band_indices,
                    id_col=id_col,
                    tile_col=tile_col,
                    morph_band_index=morph_band_index
                )
                if extracted:
                    print(f'model {run_number}: PATCH EXTRACTION FINISHED')
                else:
                    print(f'model {run_number}: PATCH EXTRACTION SKIPPED (reusing patches on disk)')

            # ---- Stage 2: load all patch features, standardise and PCA-reduce -----
            with stage("Stage 2: Initial Features & PCA"):
                samples, samples_ids = create_vect(run_number, path_model_dir,
                                                   save_params_path=fitted('stage2_pca.npz'))

            # ---- Stage 3: compress patches into a K-Means codebook ---------------
            with stage("Stage 3: K-Means Codebook"):
                nodes, scaled_samples = optimized_model(run_number, samples,
                                                        save_params_path=fitted('stage3_codebook.npz'))
                # `samples` and `scaled_samples` are the same array (standardised in place).
                # Both names must go before the memory can be freed.
                del samples
                gc.collect()

            # ---- Stage 4: HAC on the nodes -> visual-word label for every patch ---
            with stage("Stage 4: Constrained HAC & Label Assignment"):
                clust1_labels, nr_clust = agg_model(run_number, threads, nr_hac_clusters, nodes, scaled_samples,
                                                    samples_ids, save_params_path=fitted('stage4_words.npz'))
                del nodes, scaled_samples
                gc.collect()

            # ---- Stage 5: TF-IDF bag-of-visual-words vector for every object ------
            with stage("Stage 5: TF-IDF Feature Vector"):
                # The dense matrix is written to disk in blocks rather than returned.
                _, final_object_ids = final_features(
                    run_number, samples_ids, threads, clust1_labels, nr_clust,
                    save_path=os.path.join(path_model_dir, 'FINAL_FEATURE_VECT.npy'),
                    save_params_path=fitted('stage5_tfidf.npz')
                )
                print(f'model {run_number}: THE FINAL FEATURE VECTOR HAS BEEN CREATED')
                np.save(os.path.join(path_model_dir, 'FINAL_OBJECT_IDS.npy'), final_object_ids)

                del final_object_ids, clust1_labels, samples_ids
                gc.collect()

            # ---- Stage 6: final clustering of objects -----------------------------
            with stage("Stage 6: Final Galaxy Clustering"):
                obj_catalogue = kmeans_model(run_number, path_model_dir, threads, object_catalogue,
                                             save_params_dir=fitted_dir)
                # Free the input catalogue before Stage 7 forks its workers.
                del object_catalogue
                gc.collect()

            # ---- Stage 7: visual inspection montages ------------------------------
            if make_montages:
                with stage("Stage 7: Image Montages"):
                    image_montage(
                        run_number=run_number,
                        threads=threads,
                        path_data_dir=path_data_dir,
                        path_model_dir=path_model_dir,
                        obj_catalogue=obj_catalogue,
                        rgb_band_indices=rgb_band_indices,
                        mono_band_index=mono_band_index,
                        max_workers=montage_max_workers
                    )
            return obj_catalogue

        if mode == 'refine':
            # ---- Stage 9: re-cluster the marked clusters (blends / interactions) ----
            with stage("Stage 9: Blend / Interaction Refinement"):
                run_refine(path_model_dir, path_data_dir, run_number, refine_clusters, threads,
                           catalog_path, id_col, available_bands, rgb_band_indices, mono_band_index,
                           psf_path=refine_psf_path, montage_max_workers=montage_max_workers,
                           user_thresholds=refine_thresholds)
            obj_catalogue = None

        elif mode == 'full':
            # ---- Stage 0: select the objects to classify --------------------------
            with stage("Stage 0: Catalogue Load & Filter"):
                object_catalogue = load_and_filter_catalog(catalog_path=catalog_path, **cuts)
                os.makedirs(path_model_dir, exist_ok=True)

            box = [object_catalogue]
            del object_catalogue
            obj_catalogue = run_stages(box, fitted_dir=None, make_montages=True)

        else:
            # ---- Stage 0: index all catalogues, draw and load the training sample --
            with stage("Stage 0: Catalogue Index & Training Sample"):
                print(f'model {run_number}: INDEXING THE CATALOGUE(S)')
                files, index = build_catalogue_index(catalog_path, ra_col=ra_col, **cuts)
                train_pos = sample_training_rows(len(index), train_subset_size, subset_seed)
                print(f'model {run_number}: {len(index)} galaxies selected from {len(files)} catalogue file(s); '
                      f'training on {len(train_pos)} of them (seed {subset_seed})')
                object_catalogue = materialize_rows(files, index.iloc[train_pos], id_col=id_col, tile_col=tile_col)
                del train_pos
                gc.collect()
                os.makedirs(path_model_dir, exist_ok=True)

            # A finished training run with identical inputs is reused, so an
            # interrupted prediction phase does not repeat the training.
            fitted_dir = os.path.join(path_model_dir, 'fitted_model')
            os.makedirs(fitted_dir, exist_ok=True)
            marker_path = os.path.join(fitted_dir, 'TRAINING_DONE.json')
            train_settings = {
                'training_ids_sha256': hashlib.sha256(
                    np.sort(object_catalogue['object_id'].to_numpy()).tobytes()).hexdigest(),
                'n_training': int(len(object_catalogue)),
                'patch_size': int(patch_size), 'patch_step': float(patch_step),
                'radial_width': float(radial_width), 'nr_hac_clusters': int(nr_hac_clusters),
                'ml_band_indices': [int(b) for b in ml_band_indices],
                'path_data_dir': os.path.abspath(path_data_dir),
            }
            # Recorded only for a non-default band, so older markers still match.
            if morph_band_index != ml_band_indices[0]:
                train_settings['morph_band_index'] = int(morph_band_index)
            previous = None
            if os.path.exists(marker_path):
                with open(marker_path) as f:
                    previous = json.load(f)

            if previous == train_settings:
                print(f'model {run_number}: REUSING THE FITTED MODEL IN {fitted_dir} (training inputs unchanged)')
                obj_catalogue = None
            else:
                if os.path.exists(marker_path):
                    os.remove(marker_path)
                box = [object_catalogue]
                del object_catalogue
                obj_catalogue = run_stages(box, fitted_dir=fitted_dir, make_montages=train_montages)
                with open(marker_path + '.tmp', 'w') as f:
                    json.dump(train_settings, f, indent=2)
                os.replace(marker_path + '.tmp', marker_path)
            object_catalogue = None
            gc.collect()

            # ---- Stage 8: label every selected galaxy, batch by batch in RA --------
            with stage("Stage 8: RA-Batched Prediction"):
                predict_in_ra_batches(
                    index, files, path_model_dir, run_number, threads, window_size,
                    radial_width, patch_step, path_data_dir, ml_band_indices,
                    ra_step_deg=ra_step_deg, max_batch_galaxies=max_batch_galaxies, mem=mem,
                    id_col=id_col, tile_col=tile_col, ra_col=ra_col,
                    morph_band_index=morph_band_index)
                del index
                gc.collect()

        total_elapsed = time.perf_counter() - pipeline_start

        print(f"\n{'=' * 72}")
        print(f"model {run_number}: RUNTIME SUMMARY")
        print(f"{'=' * 72}")
        for stage_name, dt in stage_times:
            pct = (dt / total_elapsed * 100.0) if total_elapsed > 0 else 0.0
            print(f"  {stage_name:<42} {_format_duration(dt)}  ({pct:5.1f}%)")
        print(f"{'-' * 72}")
        print(f"  {'TOTAL PIPELINE TIME':<42} {_format_duration(total_elapsed)}  (100.0%)")
        print(f"{'=' * 72}\n")

        if mem:
            mem.summary()

    return obj_catalogue
