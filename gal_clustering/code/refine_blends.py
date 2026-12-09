"""
``mode='refine'``: re-cluster the galaxies of chosen ("marked") morphological
clusters to separate star blends, galaxy pairs without visible interaction and
interacting systems.

It runs on a finished run in ``path_model_dir`` and never repeats Stages 1-8:

* after ``mode='full'`` the marked galaxies are read from
  ``final_morph_clust<run>.npz``;
* after ``mode='train_and_predict'`` they are read from every
  ``predictions/predictions_model_<run>_*.npz`` batch file.

Steps
-----
1. Collect the marked galaxies (``orig_label`` in ``refine_clusters``).
2. Build an empirical PSF per band from bright compact companions in up to
   30,000 of them (``refine_measure.build_empirical_psf``).
3. Measure every marked cutout (``refine_measure.measure_galaxy``), in chunks
   of 2,000 galaxies saved to ``_refine_work_<run>/`` so an interrupted run
   resumes where it stopped.
4. Two-level K-Means (each: robust scaling, PCA to 95% variance, silhouette
   sweep with Mini-Batch K-Means, final K-Means):
     level 1 - galaxies with a companion, on the star measurements of their
               most star-like companion. A level-1 group is a *star group* if
               its median size_ratio < 1.3 and median ring_index > 0.7 (or its
               median flat-core size >= 3 px). Its members whose own companion
               passed the per-companion star test keep that group; the others
               go on to level 2.
     level 2 - all other galaxies, on the counts, target and pair measurements.
   ``refined_label`` numbers the star groups first, then the level-2 groups.
   In train_and_predict mode the model is fitted on a random sample of
   ``refine_train_size`` marked galaxies and then labels all of them.
5. Write the single data product and the viewing aids, then delete the work
   folder.

Outputs (in path_model_dir)
---------------------------
* final_morph_clust<run>_refined.npz - one row per marked galaxy: object_id,
  orig_label, refined_label, refined_silhouette, features (float32,
  n_galaxies x n_features), feature_names, every input-catalogue column, and
  refine_settings (JSON text; a rerun with identical settings is skipped).
* silhouette_curve_refined_level1_model_<run>.png, ..._level2_...png
* refined_group_summary_model_<run>.png - median measurements per group
* refined_psf_check_model_<run>.png - the empirical PSF and its star sample
* montage_<run>_refined_<style>/group_<G>_<style>.png, styles rgb, mono,
  unsharp_large, unsharp_small, lsb; the companion the label is based on is
  circled (not in lsb).
* train_and_predict only: fitted_model/refine_model.npz (PSF, scaling, PCA,
  K-Means centres, star-group map), reused while its settings are unchanged
  so later runs label new marked galaxies with the same groups.
"""
import gc
import glob
import hashlib
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display; must be set before pyplot is imported
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from tqdm import tqdm

import refine_measure as rm
from catalogue_io import resolve_catalog_paths, _read_table, gather_catalogue_columns
from create_kmeans_model import compute_fast_per_sample_silhouette
from image_montage import make_plot_lupton, make_plot_mono, make_plot_unsharp

VERSION = 1
CHUNK = 2000            # galaxies per resumable work chunk
PSF_SAMPLE = 30000      # galaxies searched for PSF stars
SIL_SAMPLE = 10000      # galaxies used to estimate each silhouette score in the sweep

# ---- how each measurement enters the clustering ----
LOG10 = {'s_size_ratio', 's_spike_power', 's_sep', 's_flux_ratio', 'p_sep', 'p_flux_ratio', 'p_bridge'}
LOG1P = {'n_components', 'n_star_like', 'n_galaxy_comp', 's_psf_likeness', 's_n_flat', 't_tidal_length'}
FLAGS = {n for n in rm.FEATURE_NAMES if n.startswith('f_')}
LEVEL1 = [n for n in rm.FEATURE_NAMES if n.startswith('s_')] + ['f_ring_measured']
LEVEL2 = ([n for n in rm.FEATURE_NAMES if n[:2] in ('n_', 't_', 'p_')]
          + ['f_has_companion', 'f_has_gal_comp', 'f_asym_ok'])
STYLES = ('rgb', 'mono', 'unsharp_large', 'unsharp_small', 'lsb')


def _sha(values):
    return hashlib.sha256(np.asarray(values).astype(str).astype(np.bytes_).tobytes()).hexdigest()


def _constants():
    """Measurement constants, so a change of any of them invalidates old work."""
    return {k: getattr(rm, k) for k in dir(rm) if k.isupper() and isinstance(getattr(rm, k), (int, float))}


# --------------------------------------------------------------------------
# 1. Marked galaxies
# --------------------------------------------------------------------------
def detect_source(path_model_dir, run_number):
    """'train_and_predict' if the run has prediction batches, else 'full'."""
    pred = glob.glob(os.path.join(path_model_dir, 'predictions', f'predictions_model_{run_number}_*.npz'))
    pred = [p for p in pred if not p.endswith('.tmp.npz')]
    if pred and os.path.exists(os.path.join(path_model_dir, 'predictions', 'PREDICTION_PLAN.json')):
        return 'train_and_predict', sorted(pred)
    full = os.path.join(path_model_dir, f'final_morph_clust{run_number}.npz')
    if os.path.exists(full):
        return 'full', [full]
    raise FileNotFoundError(f"No finished run found in {path_model_dir}: neither prediction batches nor "
                            f"final_morph_clust{run_number}.npz exist.")


def collect_marked(source, files, path_model_dir, refine_clusters, catalog_path, id_col):
    """Table of the marked galaxies (object_id, orig_label, tile_index,
    catalog_file, catalog_row) and the list of catalogue files."""
    marked = set(int(c) for c in refine_clusters)
    parts = []
    if source == 'train_and_predict':
        with open(os.path.join(path_model_dir, 'predictions', 'PREDICTION_PLAN.json')) as f:
            cat_files = json.load(f)['catalog_files']
        for p in files:
            with np.load(p, allow_pickle=True) as d:
                lab = d['labels']
                sel = np.isin(lab, list(marked))
                if not sel.any():
                    continue
                part = {'object_id': d['object_id'][sel], 'orig_label': lab[sel].astype(np.int32),
                        'catalog_file': d['catalog_file'][sel], 'catalog_row': d['catalog_row'][sel]}
                part['tile_index'] = d['tile_index'][sel] if 'tile_index' in d.files else np.full(sel.sum(), np.nan)
            parts.append(pd.DataFrame(part))
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        with np.load(files[0], allow_pickle=True) as d:
            lab = d['labels']
            sel = np.isin(lab, list(marked))
            table = pd.DataFrame({'object_id': d['object_id'][sel], 'orig_label': lab[sel].astype(np.int32),
                                  'tile_index': d['tile_index'][sel] if 'tile_index' in d.files
                                  else np.full(sel.sum(), np.nan)})
        # Locate every marked galaxy in the input catalogue(s) by its ID
        # (first file wins, as in the main pipeline).
        cat_files = resolve_catalog_paths(catalog_path)
        file_no = np.full(len(table), -1, np.int64)
        row_no = np.full(len(table), -1, np.int64)
        want = pd.Index(table['object_id'])
        for fno, path in enumerate(cat_files):
            todo = file_no < 0
            if not todo.any():
                break
            ids = _read_table(path, [id_col])[id_col]
            ser = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
            ser = ser[~ser.index.duplicated(keep='first')]
            pos = ser.reindex(want[todo]).to_numpy()
            hit = ~pd.isna(pos)
            idx = np.flatnonzero(todo)[hit]
            file_no[idx] = fno
            row_no[idx] = pos[hit].astype(np.int64)
        if (file_no < 0).any():
            raise KeyError(f"{int((file_no < 0).sum())} marked galaxies were not found in the catalogue "
                           f"({catalog_path}); was the catalogue changed after the run?")
        table['catalog_file'], table['catalog_row'] = file_no, row_no
    if table.empty:
        raise ValueError(f"No galaxies found with labels {sorted(marked)}.")
    return table.reset_index(drop=True), cat_files


# --------------------------------------------------------------------------
# 2-3. PSF and measurements (worker processes)
# --------------------------------------------------------------------------
_W = {}


def _init_worker(path_data_dir, vis_i, red_i, psf=None, fwhm=None):
    np.seterr(all='ignore')
    _W.update(dir=path_data_dir, vis_i=vis_i, red_i=red_i, psf=psf, fwhm=fwhm)


def _psf_task(args):
    obj_id, tile = args
    try:
        return rm.psf_candidates(np.load(rm.cutout_path(_W['dir'], obj_id, tile)), _W['vis_i'])
    except Exception:
        return []


def _measure_task(args):
    obj_id, tile = args
    try:
        f, meta = rm.measure_galaxy(np.load(rm.cutout_path(_W['dir'], obj_id, tile)),
                                    _W['psf'], _W['fwhm'], _W['vis_i'], _W['red_i'])
    except Exception as e:
        print(f"refine: could not measure {obj_id}: {e}")
        f = None
    if f is None:
        return np.full(rm.N_FEATURES, np.nan, np.float32), np.full(rm.N_META, np.nan, np.float32), False
    return f.astype(np.float32), meta.astype(np.float32), True


def build_psf(table, rows, path_data_dir, vis_i, red_i, n_bands, threads, seed):
    rng = np.random.default_rng(seed)
    if len(rows) > PSF_SAMPLE:
        rows = np.sort(rng.choice(rows, PSF_SAMPLE, replace=False))
    tasks = list(zip(table['object_id'].to_numpy()[rows], table['tile_index'].to_numpy()[rows]))
    cands = []
    with Pool(threads, initializer=_init_worker, initargs=(path_data_dir, vis_i, red_i)) as pool:
        for res in tqdm(pool.imap(_psf_task, tasks, chunksize=16), total=len(tasks), desc="PSF stars"):
            cands += res
    psf, fwhm, diag = rm.build_empirical_psf(cands, vis_i, n_bands)
    print(f"refine: PSF from {diag['n_used']} stars (of {len(cands)} candidates); "
          f"FWHM per band [px]: {np.round(fwhm, 2).tolist()}")
    return psf, fwhm, diag


def measure_all(table, work_dir, path_data_dir, vis_i, red_i, psf, fwhm, threads):
    """Measure every galaxy of ``table`` in resumable chunks."""
    n = len(table)
    n_chunks = int(np.ceil(n / CHUNK))
    todo = [c for c in range(n_chunks) if not os.path.exists(os.path.join(work_dir, f'feat_chunk_{c:05d}.npz'))]
    if todo:
        ids, tiles = table['object_id'].to_numpy(), table['tile_index'].to_numpy()
        n_todo = sum(min(CHUNK, n - c * CHUNK) for c in todo)
        bar = tqdm(total=n_todo, desc="Measuring cutouts")
        with Pool(threads, initializer=_init_worker, initargs=(path_data_dir, vis_i, red_i, psf, fwhm)) as pool:
            for c in todo:
                lo, hi = c * CHUNK, min((c + 1) * CHUNK, n)
                F = np.empty((hi - lo, rm.N_FEATURES), np.float32)
                M = np.empty((hi - lo, rm.N_META), np.float32)
                ok = np.empty(hi - lo, bool)
                for j, (f, meta, good) in enumerate(pool.imap(_measure_task, zip(ids[lo:hi], tiles[lo:hi]),
                                                              chunksize=8)):
                    F[j], M[j], ok[j] = f, meta, good
                    bar.update(1)
                path = os.path.join(work_dir, f'feat_chunk_{c:05d}.npz')
                np.savez(path[:-4] + '.tmp.npz', features=F, meta=M, measured=ok)
                os.replace(path[:-4] + '.tmp.npz', path)
        bar.close()
    F, M, ok = [], [], []
    for c in range(n_chunks):
        with np.load(os.path.join(work_dir, f'feat_chunk_{c:05d}.npz')) as d:
            F.append(d['features'])
            M.append(d['meta'])
            ok.append(d['measured'])
    return np.concatenate(F), np.concatenate(M), np.concatenate(ok)


# --------------------------------------------------------------------------
# 4. Two-level clustering
# --------------------------------------------------------------------------
def _transform(F, names):
    """Logs for long-tailed positive measurements; flags unchanged."""
    X = np.empty((F.shape[0], len(names)), np.float64)
    for j, n in enumerate(names):
        v = F[:, rm.FI[n]].astype(np.float64)
        if n in LOG10:
            v = np.log10(np.clip(v, 1e-3, None))
        elif n in LOG1P:
            v = np.log1p(np.clip(v, 0, None))
        X[:, j] = v
    return X


def fit_scaler(X, names):
    centre = np.nanmedian(X, axis=0)
    q75, q25 = np.nanpercentile(X, [75, 25], axis=0)
    scale = q75 - q25
    std = np.nanstd(X, axis=0)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))
    for j, n in enumerate(names):
        if n in FLAGS:
            centre[j], scale[j] = 0.0, 1.0
    return np.nan_to_num(centre), scale


def apply_scaler(X, centre, scale):
    Z = (X - centre) / scale
    Z = np.where(np.isfinite(Z), Z, 0.0)          # missing -> the median
    return np.clip(Z, -5, 5)


def sweep_and_fit(Z, k_range, run_number, level, plot_path):
    """Silhouette sweep over k with Mini-Batch K-Means, then a final K-Means."""
    n = len(Z)
    k_lo, k_hi = int(k_range[0]), min(int(k_range[1]), n - 1)
    if n < 3 or k_hi < 2:
        return np.mean(Z, axis=0, keepdims=True), np.zeros(n, np.int32)
    k_lo = min(max(k_lo, 2), k_hi)
    ks, scores = [], []
    for k in range(k_lo, k_hi + 1):
        lab = MiniBatchKMeans(n_clusters=k, random_state=42, n_init='auto', batch_size=8192).fit_predict(Z)
        if len(np.unique(lab)) < 2:
            continue
        sc = silhouette_score(Z, lab, sample_size=min(SIL_SAMPLE, n), random_state=42)
        ks.append(k)
        scores.append(sc)
        print(f"model {run_number}: refine level {level}: k={k} silhouette={sc:.4f}")
    best = ks[int(np.argmax(scores))] if ks else k_lo
    plt.figure(figsize=(10, 6))
    plt.plot(ks, scores, marker='o', color='b', label='Silhouette Score')
    plt.axvline(best, color='r', linestyle='--', label=f'Optimal k={best}')
    plt.title(f'Refinement level {level}: silhouette score')
    plt.xlabel('Number of groups (k)')
    plt.ylabel('Silhouette Score (Higher is Better)')
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path)
    plt.close()
    km = KMeans(n_clusters=best, random_state=42, n_init='auto').fit(Z)
    return km.cluster_centers_, km.labels_.astype(np.int32)


def _nearest(Z, centres):
    d = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(-1) if len(Z) * len(centres) < 5e7 else None
    if d is not None:
        return np.argmin(d, axis=1).astype(np.int32)
    out = np.empty(len(Z), np.int32)
    for s in range(0, len(Z), 100_000):
        out[s:s + 100_000] = np.argmin(((Z[s:s + 100_000, None, :] - centres[None]) ** 2).sum(-1), axis=1)
    return out


def fit_model(F, fit_rows, k1, k2, run_number, path_model_dir):
    """Fit both levels on ``fit_rows``. Returns a dict of arrays (the model)."""
    model = {}
    for lvl, names in ((1, LEVEL1), (2, LEVEL2)):
        X = _transform(F, names)
        model[f'l{lvl}_names'] = np.array(names)
        if lvl == 1:
            rows = fit_rows[F[fit_rows, rm.FI['f_has_companion']] == 1]
        else:
            rows = fit_rows[~np.isin(fit_rows, model['_l1_star_rows'])]
        if len(rows) == 0:
            model[f'l{lvl}_centre'] = np.zeros(len(names))
            model[f'l{lvl}_scale'] = np.ones(len(names))
            model[f'l{lvl}_pca_mean'] = np.zeros(len(names))
            model[f'l{lvl}_pca_comp'] = np.eye(len(names))
            model[f'l{lvl}_centres'] = np.zeros((0, len(names)))
            if lvl == 1:
                model['l1_star'] = np.zeros(0, bool)
                model['_l1_star_rows'] = np.zeros(0, np.int64)
            continue
        centre, scale = fit_scaler(X[rows], names)
        Z = apply_scaler(X[rows], centre, scale)
        pca = PCA(n_components=0.95, svd_solver='full').fit(Z) if len(rows) > len(names) else None
        P = pca.transform(Z) if pca is not None else Z
        plot = os.path.join(path_model_dir, f'silhouette_curve_refined_level{lvl}_model_{run_number}.png')
        centres, lab = sweep_and_fit(P, k1 if lvl == 1 else k2, run_number, lvl, plot)
        model[f'l{lvl}_centre'], model[f'l{lvl}_scale'] = centre, scale
        model[f'l{lvl}_pca_mean'] = pca.mean_ if pca is not None else np.zeros(len(names))
        model[f'l{lvl}_pca_comp'] = pca.components_ if pca is not None else np.eye(len(names))
        model[f'l{lvl}_centres'] = centres
        if lvl == 1:
            # Star groups: decided on the raw medians of the star measurements.
            star = np.zeros(len(centres), bool)
            for g in range(len(centres)):
                m = rows[lab == g]
                sr = np.nanmedian(F[m, rm.FI['s_size_ratio']]) if len(m) else np.nan
                ri = F[m, rm.FI['s_ring_index']]
                ri = np.nanmedian(ri) if np.isfinite(ri).any() else np.nan
                nf = np.nanmedian(F[m, rm.FI['s_n_flat']]) if len(m) else np.nan
                star[g] = (sr < rm.STAR_SIZE_MAX and ri > rm.STAR_RING_MIN) or nf >= rm.STAR_NFLAT_MIN
                print(f"model {run_number}: refine level 1 group {g}: n={len(m)} median size_ratio={sr:.2f} "
                      f"ring_index={ri:.2f} n_flat={nf:.1f} -> {'STAR' if star[g] else 'not star'}")
            model['l1_star'] = star
            # A galaxy only counts as a star blend if its group is a star group
            # *and* its own companion passed the per-companion star test.
            model['_l1_star_rows'] = rows[star[lab] & (F[rows, rm.FI['n_star_like']] >= 1)]
    model.pop('_l1_star_rows')
    return model


def predict(F, rows, model):
    """refined_label and refined_silhouette of ``rows``."""
    label = np.full(len(F), -1, np.int32)
    sil = np.full(len(F), np.nan, np.float32)
    star = model['l1_star']
    star_ids = np.cumsum(star) - 1                       # level-1 group -> star label
    n_star = int(star.sum())

    def project(lvl, r):
        names = list(model[f'l{lvl}_names'])
        Z = apply_scaler(_transform(F[r], names), model[f'l{lvl}_centre'], model[f'l{lvl}_scale'])
        return (Z - model[f'l{lvl}_pca_mean']) @ model[f'l{lvl}_pca_comp'].T

    def silhouette(P, lab, centres):
        if len(centres) < 2:
            return np.zeros(len(P), np.float32)
        return compute_fast_per_sample_silhouette(P.astype(np.float32), lab, centroids=centres.astype(np.float32))

    rest = rows
    if len(model['l1_centres']) and n_star:
        r1 = rows[F[rows, rm.FI['f_has_companion']] == 1]
        if len(r1):
            P = project(1, r1)
            g = _nearest(P, model['l1_centres'])
            s = silhouette(P, g, model['l1_centres'])
            # Star group *and* a companion that itself passed the star test.
            is_star = star[g] & (F[r1, rm.FI['n_star_like']] >= 1)
            label[r1[is_star]] = star_ids[g[is_star]]
            sil[r1[is_star]] = s[is_star]
            rest = rows[~np.isin(rows, r1[is_star])]
    if len(rest) and len(model['l2_centres']):
        P = project(2, rest)
        g = _nearest(P, model['l2_centres'])
        label[rest] = n_star + g
        sil[rest] = silhouette(P, g, model['l2_centres'])
    return label, sil


# --------------------------------------------------------------------------
# 5. Viewing aids
# --------------------------------------------------------------------------
def make_plot_lsb(images_data, objectID, silhouette_score, ax, vis_idx):
    """Faint-light view: log stretch of VIS from the 1-sigma level, inverted
    (dark on white), with the bright core saturated so tails and bridges show."""
    v = np.nan_to_num(np.asarray(images_data[vis_idx], dtype=np.float64))
    pos = v[v > 0]
    sig = pos.min() if pos.size else 1.0
    img = np.log10(1 + np.clip(v, 0, None) / sig)
    vmax = np.percentile(img[v > 0], 95) if pos.size else 1.0
    ax.imshow(img, cmap='gray_r', origin='lower', vmin=0, vmax=max(vmax, 1e-3))
    ax.set_axis_off()
    ax.set_title(f"{objectID}\nSil: {silhouette_score:.3f}", fontsize=10)


def _montage_group(task):
    (G, title, df, out_dirs, path_data_dir, rgb_i, mono_i, vis_i) = task
    n = len(df)
    if n >= 30:
        s = df.sort_values('sil', ascending=False)
        df = pd.concat([s.head(10), s.iloc[10:-10].sample(n=10, random_state=42), s.tail(10)])
        rows, cols = 5, 6
    else:
        df = df.sort_values('sil', ascending=False)
        cols = max(int(np.ceil(np.sqrt(n))), 1)
        rows = int(np.ceil(n / cols))
    figs = {st: plt.subplots(rows, cols, figsize=(cols * 4, rows * 4)) for st in STYLES}
    axes = {st: np.atleast_1d(figs[st][1]) for st in STYLES}
    for i, r in enumerate(df.itertuples()):
        p = rm.cutout_path(path_data_dir, r.object_id, r.tile_index)
        if not os.path.exists(p):
            for st in STYLES:
                axes[st].flat[i].set_axis_off()
            continue
        im = np.load(p, allow_pickle=True)
        sil = round(float(r.sil), 3)
        make_plot_lupton(im, r.object_id, sil, axes['rgb'].flat[i], rgb_i)
        make_plot_mono(im, r.object_id, sil, axes['mono'].flat[i], mono_i)
        make_plot_unsharp(im, r.object_id, sil, axes['unsharp_large'].flat[i], kernel_fraction=0.3, rgb_indices=rgb_i)
        make_plot_unsharp(im, r.object_id, sil, axes['unsharp_small'].flat[i], kernel_fraction=0.1, rgb_indices=rgb_i)
        make_plot_lsb(im, r.object_id, sil, axes['lsb'].flat[i], vis_i)
        if np.isfinite(r.cx):
            for st in STYLES[:4]:
                axes[st].flat[i].add_patch(Circle((r.cx, r.cy), r.cr, fill=False, color='yellow', lw=1.8))
    for st in STYLES:
        for i in range(len(df), axes[st].size):
            axes[st].flat[i].set_axis_off()
        fig = figs[st][0]
        fig.suptitle(f"{title} ({st})", fontsize=20)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dirs[st], f"group_{G}_{st}.png"))
        fig.clf()
        plt.close(fig)


def make_montages(table, label, sil, meta, star_label_set, run_number, path_model_dir, path_data_dir,
                  rgb_i, mono_i, vis_i, workers):
    out_dirs = {st: os.path.join(path_model_dir, f'montage_{run_number}_refined_{st}') for st in STYLES}
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)
    df = pd.DataFrame({'object_id': table['object_id'].to_numpy(), 'tile_index': table['tile_index'].to_numpy(),
                       'label': label, 'sil': sil})
    is_star = np.isin(label, list(star_label_set))
    df['cx'] = np.where(is_star, meta[:, 0], meta[:, 3])
    df['cy'] = np.where(is_star, meta[:, 1], meta[:, 4])
    # Circles drawn well outside the source, so bright stars' rings do not hide them.
    df['cr'] = np.maximum(np.where(is_star, meta[:, 2], meta[:, 5]) * 1.5, 6.0)
    tasks = []
    for G, part in df[df['label'] >= 0].groupby('label'):
        kind = 'star group' if G in star_label_set else 'level 2'
        tasks.append((int(G), f"Refined group: {G} [{kind}] | Total Objects: {len(part)}", part,
                      out_dirs, path_data_dir, rgb_i, mono_i, vis_i))
    if not tasks:
        return
    with Pool(max(1, min(workers, len(tasks)))) as pool:
        for _ in tqdm(pool.imap_unordered(_montage_group, tasks), total=len(tasks), desc="Refined montages"):
            pass


SUMMARY_FEATURES = ('n_components', 's_size_ratio', 's_ring_index', 's_spike_power', 's_n_flat',
                    't_A', 't_A_shape', 't_tidal_area', 'p_bridge', 'p_a1_align', 'p_sep', 'p_flux_ratio')


def plot_group_summary(F, label, star_label_set, path):
    groups = np.unique(label[label >= 0])
    if not len(groups):
        return
    cols = [rm.FI[n] for n in SUMMARY_FEATURES]
    med_all = np.nanmedian(F[label >= 0][:, cols], axis=0)
    q = np.nanpercentile(F[label >= 0][:, cols], [25, 75], axis=0)
    iqr = np.where((q[1] - q[0]) > 1e-9, q[1] - q[0], 1.0)
    M = np.array([np.nanmedian(F[label == g][:, cols], axis=0) for g in groups])
    Z = np.clip((M - med_all) / iqr, -3, 3)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 3, 0.45 * len(groups) + 2))
    ax.imshow(np.nan_to_num(Z), cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i in range(len(groups)):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2g}", ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(SUMMARY_FEATURES, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{g} ({'star' if g in star_label_set else 'L2'}, n={int((label == g).sum())})"
                        for g in groups], fontsize=8)
    ax.set_title('Median measurement per refined group (colour: distance from the overall median in IQR units)')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_psf_check(psf, fwhm, diag, band_names, path):
    n = psf.shape[0]
    fig, ax = plt.subplots(1, n + 2, figsize=(3.2 * (n + 2), 3.4))
    for b in range(n):
        ax[b].imshow(np.log10(psf[b] + 1e-6), origin='lower', cmap='viridis')
        ax[b].set_title(f"{band_names[b]} PSF, FWHM {fwhm[b]:.2f} px", fontsize=9)
        ax[b].set_axis_off()
    fw, snr, sel = diag['fwhm_all'], diag['snr_all'], diag['selected']
    ax[n].scatter(snr[~sel], fw[~sel], s=4, c='grey', label='candidates')
    ax[n].scatter(snr[sel], fw[sel], s=8, c='r', label=f'used ({int(sel.sum())})')
    ax[n].set_xscale('log')
    ax[n].set_ylim(0.5, 6)
    ax[n].set_xlabel('peak S/N')
    ax[n].set_ylabel('VIS FWHM [px]')
    ax[n].legend(fontsize=8)
    r = np.hypot(*(np.indices(psf.shape[1:]) - psf.shape[1] // 2))
    for b in range(n):
        prof = [psf[b][(r >= i) & (r < i + 1)].mean() for i in range(psf.shape[1] // 2)]
        ax[n + 1].semilogy(np.arange(len(prof)) + 0.5, np.array(prof) / prof[0], label=band_names[b])
    ax[n + 1].set_xlabel('radius [px]')
    ax[n + 1].set_ylabel('normalised profile')
    ax[n + 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def run_refine(path_model_dir, path_data_dir, run_number, refine_clusters, threads, catalog_path,
               id_col, available_bands, rgb_band_indices, mono_band_index, refine_train_size=None,
               subset_seed=42, k_level1=(5, 30), k_level2=(5, 30), montage_max_workers=24):
    """Run the refinement on a finished run. Returns the output path."""
    if not refine_clusters:
        raise ValueError("refine_clusters is empty: list the cluster labels to refine.")
    vis_i = available_bands.index('VIS') if 'VIS' in available_bands else 0
    red_i = len(available_bands) - 1
    source, files = detect_source(path_model_dir, run_number)
    table, cat_files = collect_marked(source, files, path_model_dir, refine_clusters, catalog_path, id_col)
    n = len(table)
    print(f"model {run_number}: REFINING {n} galaxies of clusters {sorted(int(c) for c in refine_clusters)} "
          f"(run made in mode '{source}')")

    fit_settings = {
        'version': VERSION, 'refine_clusters': sorted(int(c) for c in refine_clusters),
        'k_level1': [int(k) for k in k_level1], 'k_level2': [int(k) for k in k_level2],
        'vis_index': vis_i, 'red_index': red_i, 'constants': _constants(),
        'refine_train_size': None if source == 'full' or refine_train_size is None else int(refine_train_size),
        'subset_seed': int(subset_seed), 'path_data_dir': os.path.abspath(path_data_dir),
    }
    settings = dict(fit_settings, source=source, n_marked=n, object_ids_sha256=_sha(table['object_id']))
    out_path = os.path.join(path_model_dir, f'final_morph_clust{run_number}_refined.npz')
    if os.path.exists(out_path):
        try:
            with np.load(out_path, allow_pickle=True) as d:
                old = json.loads(str(d['refine_settings']))
        except Exception:
            old = None
        if old == settings:
            print(f"model {run_number}: refined catalogue is up to date ({out_path}); nothing to do.")
            return out_path

    work_dir = os.path.join(path_model_dir, f'_refine_work_{run_number}')
    marker = os.path.join(work_dir, 'WORK_SETTINGS.json')
    work_settings = {k: settings[k] for k in ('version', 'source', 'n_marked', 'object_ids_sha256',
                                              'vis_index', 'red_index', 'constants', 'path_data_dir')}
    if os.path.exists(marker):
        with open(marker) as f:
            if json.load(f) != work_settings:
                print(f"model {run_number}: settings changed; discarding old refinement work.")
                shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    with open(marker, 'w') as f:
        json.dump(work_settings, f, indent=2)

    # Fit sample: all marked galaxies (full) or a random sample (train_and_predict).
    rng = np.random.default_rng(subset_seed)
    if source == 'train_and_predict' and refine_train_size is not None and int(refine_train_size) < n:
        sample = np.sort(rng.choice(n, int(refine_train_size), replace=False))
    else:
        sample = np.arange(n)

    # Reuse a fitted model (train_and_predict only) while its settings match.
    fitted_path = os.path.join(path_model_dir, 'fitted_model', 'refine_model.npz')
    model = None
    if source == 'train_and_predict' and os.path.exists(fitted_path):
        with np.load(fitted_path, allow_pickle=True) as d:
            if json.loads(str(d['fit_settings'])) == fit_settings:
                model = {k: d[k] for k in d.files if k != 'fit_settings'}
                print(f"model {run_number}: reusing the fitted refinement model {fitted_path}")

    # ---- PSF ----
    psf_path = os.path.join(work_dir, 'psf.npz')
    if model is not None:
        psf, fwhm = model['psf'], model['psf_fwhm']
    elif os.path.exists(psf_path):
        with np.load(psf_path, allow_pickle=True) as d:
            psf, fwhm = d['psf'], d['fwhm']
    else:
        # The PSF uses up to PSF_SAMPLE of *all* marked galaxies (more stars
        # than the training sample alone), not only the fitting sample.
        psf, fwhm, diag = build_psf(table, np.arange(n), path_data_dir, vis_i, red_i, len(available_bands),
                                    threads, subset_seed)
        plot_psf_check(psf, fwhm, diag, available_bands,
                       os.path.join(path_model_dir, f'refined_psf_check_model_{run_number}.png'))
        np.savez(psf_path, psf=psf, fwhm=fwhm)

    # ---- measurements ----
    F, META, measured = measure_all(table, work_dir, path_data_dir, vis_i, red_i, psf, fwhm, threads)
    print(f"model {run_number}: measured {int(measured.sum())} of {n} galaxies")

    # ---- clustering ----
    if model is None:
        fit_rows = sample[measured[sample]]
        model = fit_model(F, fit_rows, k_level1, k_level2, run_number, path_model_dir)
        model['psf'], model['psf_fwhm'] = psf, fwhm
        if source == 'train_and_predict':
            os.makedirs(os.path.dirname(fitted_path), exist_ok=True)
            np.savez(fitted_path[:-4] + '.tmp.npz', fit_settings=json.dumps(fit_settings), **model)
            os.replace(fitted_path[:-4] + '.tmp.npz', fitted_path)
    label, sil = predict(F, np.flatnonzero(measured), model)
    n_star = int(model['l1_star'].sum())
    star_set = set(range(n_star))
    print(f"model {run_number}: {n_star} star groups and {len(model['l2_centres'])} level-2 groups")

    # ---- viewing aids ----
    plot_group_summary(F, label, star_set, os.path.join(path_model_dir, f'refined_group_summary_model_{run_number}.png'))
    make_montages(table, label, sil, META, star_set, run_number, path_model_dir, path_data_dir,
                  rgb_band_indices, mono_band_index, vis_i, min(threads, montage_max_workers or threads))

    # ---- the data product ----
    arrays = {'object_id': table['object_id'].to_numpy(), 'orig_label': table['orig_label'].to_numpy(np.int32),
              'refined_label': label, 'refined_silhouette': sil, 'features': F.astype(np.float32),
              'feature_names': np.array(rm.FEATURE_NAMES)}
    reserved = set(arrays) | {'refine_settings'}
    cat = gather_catalogue_columns(cat_files, table['catalog_file'].to_numpy(), table['catalog_row'].to_numpy())
    for name, values in cat.items():
        if name == id_col:
            continue                                  # stored as object_id
        arrays[f'catalogue_{name}' if name in reserved else name] = values
    del cat
    arrays['refine_settings'] = np.array(json.dumps(settings))
    np.savez_compressed(out_path[:-4] + '.tmp.npz', **arrays)
    os.replace(out_path[:-4] + '.tmp.npz', out_path)
    print(f"model {run_number}: refined catalogue written: {out_path}")

    shutil.rmtree(work_dir, ignore_errors=True)
    gc.collect()
    return out_path
