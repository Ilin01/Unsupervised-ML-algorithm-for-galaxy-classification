"""
Prediction for ``mode='train_and_predict'``: label every selected galaxy with
the model fitted on the training sample, in batches of Right Ascension.

The fitted model is the set of files that Stages 2-6 write into
``<path_model_dir>/fitted_model/`` during training. Each new galaxy goes
through the same steps, with the same float32/float64 operations, as during
training:

    patches -> standardise + PCA -> standardise -> nearest codebook node
    -> visual word -> word counts -> TF-IDF -> SVD -> L2 norm -> K-Means label

The sky is cut into RA slices of ``ra_step_deg`` degrees, ``[low, high)``,
with the last slice closed ``[low, ra_max]``. Empty slices are skipped and a
slice with more than ``max_batch_galaxies`` galaxies is split into parts.
Galaxies without a finite RA form one extra batch at the end. Every batch is
written to its own files in ``<path_model_dir>/predictions/``; the batches are
never joined into one file. Per batch there are two files:

* ``predictions_model_<run>_batch...npz`` - labels, silhouettes, ``RA``,
  ``catalog_file``, ``catalog_row`` and every column of the input catalogue
  (multi-dimensional columns such as 68 % intervals included);
* ``id_label_featureVect_model_<run>_batch...npz`` - ``object_id``, ``labels``,
  ``silhouette_score`` and ``features`` (dense float32 TF-IDF vectors, one row
  per galaxy), the same layout as ``id_label_featureVect_model_<run>.npz`` in
  ``mode='full'``.

A batch whose two files already exist is skipped, so an interrupted run can
simply be started again.
"""
import gc
import glob
import hashlib
import json
import os
import shutil
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import Normalizer

from patch_extr import patch_extractionn
from create_final_features import count_visual_words, _save_dense_npy
from catalogue_io import gather_catalogue_columns
from create_kmeans_model import compute_fast_per_sample_silhouette

# Files written into fitted_model/ during training (see the save_params_* paths
# in __init__.run_classify) and what each holds:
#   stage2_pca.npz          standardisation + PCA projection of the patch features
#   stage3_codebook.npz     codebook nodes + their re-standardisation mean/scale
#   stage4_words.npz        visual word of every codebook node
#   stage5_tfidf.npz        idf weight of every visual word
#   stage6_svd_kmeans.npz   SVD projection, K-Means centres, silhouette centroids
#   stage6_kmeans.joblib    the fitted sklearn KMeans object (used for predict)
FITTED_FILES = ('stage2_pca.npz', 'stage3_codebook.npz', 'stage4_words.npz',
                'stage5_tfidf.npz', 'stage6_svd_kmeans.npz', 'stage6_kmeans.joblib')
# Settings of the prediction run, stored in predictions/ to detect a changed setup.
PLAN_FILE = 'PREDICTION_PLAN.json'


class FittedModel:
    """Everything needed to label new galaxies, loaded from ``fitted_dir``."""

    def __init__(self, fitted_dir):
        missing = [f for f in FITTED_FILES if not os.path.exists(os.path.join(fitted_dir, f))]
        if missing:
            raise FileNotFoundError(f"Fitted model incomplete in {fitted_dir}; missing {missing}.")

        def load(name):
            with np.load(os.path.join(fitted_dir, name)) as d:
                return {k: d[k] for k in d.files}

        pca = load('stage2_pca.npz')
        self.proj_matrix, self.proj_offset = pca['proj_matrix'], pca['proj_offset']
        code = load('stage3_codebook.npz')
        self.std_mean, self.std_scale = code['std_mean'], code['std_scale']
        # Same tree as the training label assignment (float32 nodes).
        self.tree = cKDTree(np.asarray(code['nodes'], dtype=np.float32))
        self.node_labels = load('stage4_words.npz')['node_labels']
        tf = load('stage5_tfidf.npz')
        self.n_words = int(tf['n_words'])
        # Rebuild a "fitted" transformer from the saved idf weights, without
        # refitting (refitting on the new galaxies would change the weights).
        self.tfidf = TfidfTransformer(norm='l2', sublinear_tf=True)
        self.tfidf.idf_ = tf['idf']
        self.tfidf.n_features_in_ = self.n_words
        svd = load('stage6_svd_kmeans.npz')
        self.svd_components = svd['svd_components']
        self.sil_centroids = svd['sil_centroids']
        self.kmeans = joblib.load(os.path.join(fitted_dir, 'stage6_kmeans.joblib'))

        # Fingerprint of the fitted model, so predictions from another model
        # are never mixed with these.
        h = hashlib.sha256()
        for name in FITTED_FILES:
            with open(os.path.join(fitted_dir, name), 'rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
        self.fingerprint = h.hexdigest()

    def patch_words(self, samples):
        """Visual word of every patch row (float32 patch features in).

        Replays Stages 2-4 on new patches with the saved training parameters.
        """
        x = samples @ self.proj_matrix          # Stage 2: standardise + PCA (folded)
        x -= self.proj_offset
        x -= self.std_mean                      # Stage 3: re-standardise
        x /= self.std_scale
        nearest = self.tree.query(x, k=1, workers=-1)[1].ravel()   # Stage 4
        del x
        return self.node_labels[nearest].astype(np.int32, copy=False)

    def galaxy_labels(self, samples_ids, words, block_rows=20_000, features_path=None):
        """K-Means label and silhouette of every galaxy (Stages 5-6).

        With ``features_path``, the dense float32 TF-IDF vectors (rows in the
        order of the returned ``object_ids``) are written there as a ``.npy``,
        block by block, exactly as Stage 5 writes FINAL_FEATURE_VECT.npy.
        """
        # Stage 5: word histogram per galaxy, weighted with the training idf.
        counts, object_ids = count_visual_words(samples_ids, words, self.n_words)
        tfidf_csr = self.tfidf.transform(counts, copy=False)
        del counts
        if features_path is not None:
            _save_dense_npy(tfidf_csr, features_path, block_rows=block_rows)

        # Same dense float32 product as the training projection.
        x_comp = np.empty((tfidf_csr.shape[0], self.svd_components.shape[1]), dtype=np.float32)
        for start in range(0, tfidf_csr.shape[0], block_rows):
            dense = tfidf_csr[start:start + block_rows].toarray().astype(np.float32, copy=False)
            x_comp[start:start + block_rows] = dense @ self.svd_components
            del dense
        del tfidf_csr

        # Stage 6: L2 normalise, then the nearest training K-Means centre is the
        # label; the silhouette uses the training cluster centroids.
        x_comp = Normalizer(norm='l2', copy=False).fit_transform(x_comp).astype(np.float32, copy=False)
        labels = self.kmeans.predict(x_comp).astype(np.int32, copy=False)
        sil = compute_fast_per_sample_silhouette(x_comp, labels, centroids=self.sil_centroids)
        del x_comp
        return object_ids, labels, sil.astype(np.float32, copy=False)


def plan_ra_batches(ra, ra_step_deg, max_batch_galaxies):
    """Split galaxies into RA batches.

    Returns a list of dicts with ``slice``, ``part``, ``ra_low``, ``ra_high``
    and ``rows`` (positions into ``ra``).

    Example: RA from 0.5 to 25.0 with ra_step_deg=10 gives the slices
    [0.5, 10.5), [10.5, 20.5) and [20.5, 25.0]; a slice holding 1.2M galaxies
    with max_batch_galaxies=500k becomes 3 parts of 400k each.
    """
    ra = np.asarray(ra, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(ra))
    # Positions of the galaxies with a finite RA, sorted by RA, so every slice
    # is a contiguous range of `order` found with a binary search.
    order = finite[np.argsort(ra[finite], kind='stable')]
    ra_sorted = ra[order]

    def split(rows):
        """Cut one slice into equal parts of at most max_batch_galaxies."""
        if max_batch_galaxies is None or len(rows) <= max_batch_galaxies:
            return [rows]
        return np.array_split(rows, int(np.ceil(len(rows) / max_batch_galaxies)))

    batches = []
    if len(order):
        ra_min, ra_max = float(ra_sorted[0]), float(ra_sorted[-1])
        n_slices = max(1, int(np.ceil((ra_max - ra_min) / ra_step_deg)))
        edges = ra_min + ra_step_deg * np.arange(n_slices + 1)
        for s in range(n_slices):
            last = s == n_slices - 1
            low, high = float(edges[s]), (ra_max if last else float(edges[s + 1]))
            start = np.searchsorted(ra_sorted, low, side='left')
            end = len(ra_sorted) if last else np.searchsorted(ra_sorted, high, side='left')
            if end <= start:
                continue  # empty slice
            for p, rows in enumerate(split(order[start:end])):
                batches.append({'slice': s, 'part': p, 'ra_low': low, 'ra_high': high, 'rows': rows})

    no_ra = np.flatnonzero(~np.isfinite(ra))
    if len(no_ra):
        for p, rows in enumerate(split(no_ra)):
            batches.append({'slice': None, 'part': p, 'ra_low': np.nan, 'ra_high': np.nan, 'rows': rows})
    return batches


def _batch_name(run_number, b):
    """File name of a batch, e.g.
    predictions_model_55_batch0003_part000_RA_030.000_to_040.000.npz."""
    if b['slice'] is None:
        return f"predictions_model_{run_number}_RA_nonfinite_part{b['part']:03d}.npz"
    return (f"predictions_model_{run_number}_batch{b['slice']:04d}_part{b['part']:03d}"
            f"_RA_{b['ra_low']:07.3f}_to_{b['ra_high']:07.3f}.npz")


def _features_name(name):
    """Name of the batch file that also holds the feature vectors."""
    return name.replace('predictions_model_', 'id_label_featureVect_model_', 1)


def _save_featurevect_npz(path, object_ids, labels, sil, features_npy):
    """Write ``object_id``, ``labels``, ``silhouette_score`` and ``features``
    into one ``.npz`` (same keys and dtypes as the ``mode='full'`` file).

    ``features`` is copied from the ``.npy`` file on disk into the archive, so
    the dense matrix is never held in memory. ``np.load`` reads it like any
    other array of the archive.
    """
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, object_id=object_ids, labels=labels, silhouette_score=sil)
    with zipfile.ZipFile(tmp, mode='a', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        zf.write(features_npy, arcname='features.npy')
    os.replace(tmp, path)


# Keys written by the pipeline itself; a catalogue column with one of these
# names is stored as ``catalogue_<name>`` instead.
PIPELINE_KEYS = ('object_id', 'labels', 'silhouette_score', 'RA', 'catalog_file', 'catalog_row', 'tile_index')


def _prediction_arrays(pred, files, id_col, tile_col, ra_col, empty_from):
    """Arrays for one ``predictions_model_...npz``: the pipeline columns
    followed by every column of the input catalogue for the same galaxies."""
    arrays = {c: pred[c].to_numpy() for c in PIPELINE_KEYS if c in pred.columns}
    catalogue = gather_catalogue_columns(files, pred['catalog_file'].to_numpy(),
                                         pred['catalog_row'].to_numpy(), empty_from=empty_from)
    # The same column under its own name is not stored twice.
    same = {id_col: 'object_id', tile_col: 'tile_index', ra_col: 'RA'}
    for name, values in catalogue.items():
        if same.get(name) == name:
            continue
        arrays[f'catalogue_{name}' if name in arrays else name] = values
    del catalogue
    return arrays


def _morph_setting(morph_band_index, ml_band_indices):
    """The morphology band for run markers; empty for the default (first
    selected band), so markers written before this option existed still match."""
    if morph_band_index is None or int(morph_band_index) == int(ml_band_indices[0]):
        return {}
    return {'morph_band_index': int(morph_band_index)}


def _check_plan(pred_dir, plan):
    """Refuse to mix batch files from a different model or batch layout.

    ``plan`` describes this run (model fingerprint, catalogue files, settings).
    If predictions/ already holds batch files made with a different plan, the
    run stops instead of silently skipping those batches as "done". Otherwise
    the plan is (re)written.
    """
    path = os.path.join(pred_dir, PLAN_FILE)
    existing = glob.glob(os.path.join(pred_dir, 'predictions_model_*.npz'))
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != plan and existing:
            raise RuntimeError(
                f"{pred_dir} holds predictions from a different fitted model or batch layout "
                f"(changed: {sorted(k for k in set(plan) | set(old) if old.get(k) != plan.get(k))}). "
                "Move or delete that folder, then run again.")
    elif existing:
        raise RuntimeError(f"{pred_dir} holds prediction files of unknown origin. Move or delete them, then run again.")
    with open(path + '.tmp', 'w') as f:
        json.dump(plan, f, indent=2)
    os.replace(path + '.tmp', path)


def predict_in_ra_batches(index, files, path_model_dir, run_number, threads, window_size,
                          radial_width, patch_step, path_data_dir, ml_band_indices,
                          ra_step_deg=10.0, max_batch_galaxies=500_000, mem=None,
                          id_col='object_id', tile_col='tile_index', ra_col='RA',
                          morph_band_index=None):
    """Label every galaxy of ``index`` (from ``build_catalogue_index``) batch by batch.

    Writes one ``.npz`` per batch and a ``predictions_manifest_model_<run>.csv``
    listing all batches, into ``<path_model_dir>/predictions/``. Returns the
    manifest path.

    Per batch:
      1. extract the patches of its galaxies into a scratch folder _work_<batch>/
         (same code as Stage 1 of training);
      2. map every patch to its visual word (``FittedModel.patch_words``);
      3. drop galaxies with non-finite patch features;
      4. label every galaxy (``FittedModel.galaxy_labels``) and write the
         feature-vector file, then the prediction file with all catalogue
         columns; delete the scratch folder.
    A batch whose two output files exist is skipped (resume after a crash).
    """
    fitted_dir = os.path.join(path_model_dir, 'fitted_model')
    pred_dir = os.path.join(path_model_dir, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)

    model = FittedModel(fitted_dir)
    batches = plan_ra_batches(index['RA'].to_numpy(), ra_step_deg, max_batch_galaxies)
    ids_hash = hashlib.sha256(np.sort(index['object_id'].to_numpy()).tobytes()).hexdigest()
    _check_plan(pred_dir, {
        'model_fingerprint': model.fingerprint,
        'catalog_files': files,
        'object_ids_sha256': ids_hash,
        'ra_step_deg': float(ra_step_deg),
        'max_batch_galaxies': None if max_batch_galaxies is None else int(max_batch_galaxies),
        'patch_size': int(window_size), 'patch_step': float(patch_step), 'radial_width': float(radial_width),
        'ml_band_indices': [int(b) for b in ml_band_indices],
        'path_data_dir': os.path.abspath(path_data_dir),
        # Version 2: prediction files hold every catalogue column.
        'prediction_format': 2,
        **_morph_setting(morph_band_index, ml_band_indices),
    })

    has_tile = 'tile_index' in index.columns
    manifest_path = os.path.join(pred_dir, f'predictions_manifest_model_{run_number}.csv')
    manifest = []
    last_slice = max((b['slice'] for b in batches if b['slice'] is not None), default=None)
    print(f"model {run_number}: PREDICTING {len(index)} galaxies in {len(batches)} RA batches "
          f"(step {ra_step_deg} deg, at most {max_batch_galaxies} galaxies per batch)")

    for k, b in enumerate(batches, 1):
        name = _batch_name(run_number, b)
        out_path = os.path.join(pred_dir, name)
        feat_name = _features_name(name)
        feat_path = os.path.join(pred_dir, feat_name)
        label = (f"batch {k}/{len(batches)}: RA nonfinite part {b['part']}" if b['slice'] is None else
                 f"batch {k}/{len(batches)}: RA [{b['ra_low']:.3f}, {b['ra_high']:.3f}"
                 f"{']' if b['slice'] == last_slice else ')'} part {b['part']}")
        row = {'batch': k, 'slice': b['slice'], 'part': b['part'], 'ra_low': b['ra_low'],
               'ra_high': b['ra_high'], 'n_galaxies': len(b['rows']), 'file': name,
               'features_file': feat_name}

        # Both files are written via a temporary name and os.replace, so an
        # existing file is always complete.
        if os.path.exists(out_path) and os.path.exists(feat_path):
            with np.load(out_path, allow_pickle=True) as d:
                row['n_predicted'] = int(d['labels'].shape[0])
            print(f"model {run_number}: {label}: already done, skipping")
            manifest.append(row)
            continue

        print(f"model {run_number}: {label}: {len(b['rows'])} galaxies")
        batch = index.iloc[b['rows']]
        if has_tile:
            # Galaxies of the same tile next to each other: fewer directory switches.
            batch = batch.sort_values(['tile_index', 'object_id'], kind='stable')
        batch = batch.reset_index(drop=True)

        # Patches of this batch only, in a scratch folder removed afterwards.
        work_dir = os.path.join(pred_dir, f'_work_{os.path.splitext(name)[0]}')
        patch_extractionn(
            path_model_dir=work_dir, threads=threads, window_size=window_size,
            radial_width=radial_width, patch_step=patch_step, object_catalogue=batch,
            path_data_dir=path_data_dir, ml_band_indices=ml_band_indices,
            id_col='object_id', tile_col='tile_index' if has_tile else None,
            morph_band_index=morph_band_index)

        # Visual words chunk by chunk, so only one chunk of raw patch features
        # is in memory at a time.
        ids_parts, word_parts, bad = [], [], []
        patch_dir = os.path.join(work_dir, 'patches')
        for s_file, i_file in zip(sorted(glob.glob(os.path.join(patch_dir, 'samples_chunk_*.npy'))),
                                  sorted(glob.glob(os.path.join(patch_dir, 'samples_object_id_chunk_*.npy')))):
            samples = np.load(s_file)
            if samples.dtype != np.float32:
                samples = samples.astype(np.float32)
            ids = np.load(i_file)
            finite = np.isfinite(samples).all(axis=1)
            if not finite.all():
                bad.append(np.unique(ids[~finite]))
            ids_parts.append(ids)
            word_parts.append(model.patch_words(samples))
            del samples, ids, finite

        n_bad = 0
        have_patches = bool(ids_parts)
        if have_patches:
            samples_ids = np.concatenate(ids_parts)
            words = np.concatenate(word_parts)
            del ids_parts, word_parts
            if bad:
                # A galaxy with any non-finite patch is left out (training would stop on it).
                bad = np.unique(np.concatenate(bad))
                n_bad = len(bad)
                keep = ~np.isin(samples_ids, bad)
                samples_ids, words = samples_ids[keep], words[keep]
                del keep
                print(f"WARNING: {n_bad} galaxies in this batch have non-finite patch features and were left out.")

        features_npy = os.path.join(work_dir, 'features.npy')
        # No usable galaxy in this batch: still write empty files so the batch
        # counts as done.
        if not have_patches or len(samples_ids) == 0:
            object_ids = np.empty(0, dtype=index['object_id'].dtype)
            labels = np.empty(0, dtype=np.int32)
            sil = np.empty(0, dtype=np.float32)
            os.makedirs(work_dir, exist_ok=True)
            np.save(features_npy, np.empty((0, model.n_words), dtype=np.float32))
        else:
            object_ids, labels, sil = model.galaxy_labels(samples_ids, words, features_path=features_npy)
            del samples_ids, words

        # Same content and layout as id_label_featureVect_model_<run>.npz of mode='full'.
        _save_featurevect_npz(feat_path, object_ids, labels.astype(np.int32, copy=False),
                              sil.astype(np.float32, copy=False), features_npy)

        pred = pd.DataFrame({'object_id': object_ids, 'labels': labels, 'silhouette_score': sil})
        # Attach RA, catalog_file and catalog_row of each labelled galaxy, which
        # locate its full row in the input catalogue.
        pred = pred.merge(batch, on='object_id', how='left')
        arrays = _prediction_arrays(pred, files, id_col, tile_col, ra_col,
                                    empty_from=batch['catalog_file'].to_numpy())
        tmp_path = out_path[:-4] + '.tmp.npz'
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, out_path)
        del arrays
        row['n_predicted'] = len(pred)
        row['n_nonfinite_dropped'] = n_bad
        manifest.append(row)
        print(f"model {run_number}: {label}: {len(pred)} galaxies labelled -> {name}, {feat_name}")

        shutil.rmtree(work_dir, ignore_errors=True)
        del batch, pred, object_ids, labels, sil
        gc.collect()
        if mem:
            mem.log(label)

        # Keep the manifest current, so it is useful even if the run stops.
        pd.DataFrame(manifest).to_csv(manifest_path, index=False)

    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    print(f"model {run_number}: PREDICTION FINISHED. Manifest: {manifest_path}")
    return manifest_path
