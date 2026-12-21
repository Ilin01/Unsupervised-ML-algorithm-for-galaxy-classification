"""
``mode='refine'``: sort the galaxies of chosen ("marked") morphological
clusters into nine classes: interacting pairs, disturbed single galaxies,
galaxy blends without visible interaction and single galaxies, each split
into "no star in the image" and "_with_star" (a star blended with it), and
'in_star_halo' (the galaxy lies inside a bright star's halo).

It runs on a finished run in ``path_model_dir`` and never repeats Stages 1-8:

* after ``mode='full'`` the marked galaxies are read from
  ``final_morph_clust<run>.npz``;
* after ``mode='train_and_predict'`` they are read from every
  ``predictions/predictions_model_<run>_*.npz`` batch file.

Steps
-----
1. Collect the marked galaxies (``orig_label`` in ``refine_clusters``).
2. PSF per band: read from ``psf_path`` if given (FITS or .npz, see
   ``load_psf``); else built from bright compact companions in up to 30,000
   marked galaxies (``refine_measure.build_empirical_psf``); if fewer than
   PSF_MIN_STARS usable stars are found (small cutouts, e.g. dwarfs), the
   default Euclid DR1 PSF shipped in gal_clustering/data/ is used, with a
   warning. The PSF used is saved as refined_psf_model_<run>.npz.
3. Measure every marked cutout (``refine_measure.measure_galaxy``), in chunks
   of 2,000 galaxies saved to ``_refine_work_<run>/`` so an interrupted run
   resumes where it stopped.
4. Classify by fixed rules (``classify``; nothing is fitted, so a galaxy gets
   the same class in any sample):
     interacting        - disturbed, with a galaxy companion;
     interacting_single - disturbed, no galaxy companion;
     galaxy_blend       - not disturbed, with a galaxy companion;
     single             - not disturbed, no galaxy companion;
   each with the suffix _with_star when a companion passed the star test;
     in_star_halo       - the galaxy lies inside the halo of a bright, spiked
                          star (takes priority over the four classes).
   Stars do not decide the rest: their PSF model (and, for bright stars, the
   radial halo profile) is subtracted, their pixels, halo and spikes left
   out before the disturbance is measured, and they are not galaxy
   companions.
   Disturbed: a coherent tidal structure outside r80 holds >= DISTURB_TIDAL
   of the flux (beyond that of its symmetric noise twins - the same galaxy
   made symmetric, with new noise, cut at 1 sigma) AND either the outline of
   the target's light is asymmetric (shape asymmetry above the twins' by
   >= DISTURB_SHAPE and by >= DISTURB_NSIGMA times the twins' spread) or its
   light is (light asymmetry above the twins' by >= DISTURB_LIGHT). Both are
   rotated about the nucleus, so a lopsided disc or an off-centre bulge
   counts. Measured against the twin, noise and the ragged 1-sigma
   mask edge do not count, so the rule holds for small, faint galaxies
   (dwarfs, distant galaxies) as for large, bright ones. A pair is disturbed
   when either galaxy is (the companion measured against its own twins). A
   detection that cannot be measured is an 'artefact': in practice a
   satellite trail or a bright star's diffraction spike, not a galaxy.
5. Write the single data product and the viewing aids, then delete the work
   folder. When only the class rules changed (same marked galaxies, data,
   PSF and measurement code), a rerun reuses the measurements saved in the
   refined catalogue and only redoes the classes, plots and montages.

Outputs (in path_model_dir)
---------------------------
* final_morph_clust<run>_refined.npz - one row per marked galaxy: object_id,
  orig_label, refined_label (0-8 in the CLASSES order, -1 = artefact: not
  measurable, a trail or a spike), refined_class (the class name or 'artefact'),
  has_star (a star blended with the galaxy), disturbance_score (x_A_shape),
  features (float32, n_galaxies x n_features), feature_names,
  companion_circles (x, y, r of the star and of the galaxy companion, for
  the montages), every input-catalogue column, and refine_settings (JSON
  text; a rerun with identical settings is skipped).
* refined_psf_model_<run>.npz - the PSF used (psf, fwhm), reusable as psf_path
* refined_psf_check_model_<run>.png - the empirical PSF and its star sample
* refined_disturbance_model_<run>.png - disturbance scores and the threshold
* refined_class_summary_model_<run>.png - median measurements per class
* montage_<run>_refined/<class>/<class>_<NN>.png - 300 random galaxies of
  each class in panels of 20; per galaxy the RGB cutout (star circled in
  cyan, galaxy companion in yellow), VIS with a faint-light stretch, the
  light residual (image minus its 180-degree rotation about the nucleus)
  and the shape residual (the 1-sigma outline against its rotation).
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
from tqdm import tqdm

import refine_measure as rm
from catalogue_io import resolve_catalog_paths, _read_table, gather_catalogue_columns
from astropy.visualization import make_lupton_rgb

VERSION = 18            # classification and montage version
MEASURE_VERSION = 10    # measurement version (features); unchanged: measurements are reused
CHUNK = 2000            # galaxies per resumable work chunk
PSF_SAMPLE = 30000      # galaxies searched for PSF stars
PSF_SEED = 42
PSF_MIN_STARS = 20      # fewer usable stars than this: use the default PSF instead
# Default PSF shipped with the code: empirical Euclid DR1 MER PSF (VIS, Y, J, H;
# 0.1 arcsec/px, 25x25), used when the sample holds too few PSF stars.
DEFAULT_PSF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'data', 'euclid_dr1_psf.fits')

# ---- the classes, in refined_label order ----
BASE_CLASSES = ('interacting', 'interacting_single', 'galaxy_blend', 'single')
CLASSES = tuple(c + sfx for c in BASE_CLASSES for sfx in ('', '_with_star')) + ('in_star_halo',)
ARTEFACT = 'artefact'   # refined_label -1: not measurable (a satellite trail or a diffraction spike, not a galaxy)
# 'in_star_halo': the galaxy lies inside the halo of a bright, spiked star, so
# its disturbance cannot be judged. A cutout whose central object is itself a
# star (f_target_star) goes to galaxy_blend_with_star.
# A galaxy is disturbed when a coherent tidal structure (tail, plume, bridge,
# shell) lies outside its r80 ellipse, holding >= DISTURB_TIDAL of its flux
# beyond what its symmetric noise twins show (x_tidal_flux), AND either
# (1) the outline of its light is asymmetric: its shape asymmetry exceeds the
# twins' by >= DISTURB_SHAPE and by >= DISTURB_NSIGMA times the twins' spread
# (x_A_shape, x_A_shape_err), or (2) its light is asymmetric: light asymmetry
# exceeds the twins' by >= DISTURB_LIGHT (x_A; catches lopsided bulges and
# distortions inside the outline, and overlapping pairs whose shared outline
# is left out). Both asymmetries are measured about the nucleus. The tidal
# condition keeps out galaxies that are irregular or clumpy all over (common
# among dwarfs) but show no tidal feature. A strongly asymmetric target needs
# no tidal structure: shape asymmetry >= DISTURB_SHAPE_STRONG (and >=
# DISTURB_NSIGMA times the twins' spread) or light asymmetry >= DISTURB_LIGHT
# is enough on its own (lopsided galaxies whose tails are too faint to
# detect). This route is not used for the companion, whose shape asymmetry is
# often raised by a segment cut off at the cutout edge or by the target.
# See refine_measure.noise_twin.
# Calibrated by eye on Euclid galaxies of 10^7-10^12 Msun at z < 0.5.
DISTURB_SHAPE = 0.06
DISTURB_NSIGMA = 3.0
DISTURB_LIGHT = 0.20
DISTURB_TIDAL = 0.005
DISTURB_SHAPE_STRONG = 0.15
# A galaxy is 'in_star_halo' when the visible halo of a spiked star (peak >=
# rm.SPIKE_SNR, halo larger than the galaxy) reaches to within this many r50
# of the galaxy's half-light ellipse (feature star_halo_reach). Calibrated by
# eye: from about -2.5 on the galaxy sits inside the halo.
HALO_REACH = -2.5
# The class thresholds above, by the names users set them with
# (run_classify(refine_thresholds=...)); a change only redoes the classes.
DEFAULT_THRESHOLDS = {'disturb_shape': DISTURB_SHAPE, 'disturb_nsigma': DISTURB_NSIGMA,
                      'disturb_light': DISTURB_LIGHT, 'disturb_tidal': DISTURB_TIDAL,
                      'disturb_shape_strong': DISTURB_SHAPE_STRONG, 'halo_reach': HALO_REACH}
MONTAGE_N = 300         # random galaxies shown per class
MONTAGE_PER_PANEL = 20  # galaxies per montage panel (image)
MONTAGE_COLS = 4        # galaxies per panel row
SEG_COLOUR = 'magenta'  # outline of the target's segment in the montages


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


def _init_worker(path_data_dir, vis_i, red_i, psf=None, fwhm=None, rgb_i=None):
    np.seterr(all='ignore')
    _W.update(dir=path_data_dir, vis_i=vis_i, red_i=red_i, psf=psf, fwhm=fwhm, rgb_i=rgb_i)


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


def _psf_stamp(a, name, path):
    """One band of a user PSF as a centred, normalised (2*PSF_HALF+1)^2 stamp."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64))
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] % 2 == 0:
        raise ValueError(f"PSF {name!r} in {path} must be a square image with an odd number of pixels "
                         f"(the PSF centred on the central pixel), not {a.shape}.")
    n, h = a.shape[0], rm.PSF_HALF
    out = np.zeros((2 * h + 1, 2 * h + 1))
    c = n // 2
    k = min(c, h)
    out[h - k:h + k + 1, h - k:h + k + 1] = a[c - k:c + k + 1, c - k:c + k + 1]
    if out.sum() <= 0:
        raise ValueError(f"PSF {name!r} in {path} has no positive flux.")
    return out / out.sum()


def load_psf(path, band_names):
    """Read a PSF file and return (psf (n_bands, 25, 25), fwhm (n_bands,)) in
    the order of ``band_names``.

    Accepted formats (same pixel scale as the cutouts, PSF centred on the
    central pixel of an odd-sized square stamp; larger stamps are cut to
    25x25, smaller ones padded; each band is normalised to sum 1):

    * FITS with one image extension per band, named by EXTNAME (e.g. VIS, Y,
      J, H; case does not matter);
    * FITS with one 3D cube (n_bands, ny, nx), bands in ``band_names`` order or
      named by header keywords BAND1, BAND2, ...;
    * FITS with one 2D image, for a single band;
    * .npz with ``psf`` (n_bands, ny, nx) and optionally ``bands`` (names), as
      written by this step (refined_psf_model_<run>.npz).
    """
    want = [str(b).upper() for b in band_names]
    stamps = {}
    if path.lower().endswith('.npz'):
        with np.load(path, allow_pickle=True) as d:
            cube = np.asarray(d['psf'])
            names = [str(b).upper() for b in d['bands']] if 'bands' in d.files else None
        if names is None and len(cube) != len(want):
            raise ValueError(f"{path} has {len(cube)} PSF bands and no band names; need {len(want)}.")
        for i, a in enumerate(cube):
            stamps[names[i] if names else want[i]] = a
    else:
        from astropy.io import fits
        with fits.open(path) as hdul:
            images = [h for h in hdul if h.data is not None and np.ndim(h.data) >= 2]
            named = [h for h in images if h.header.get('EXTNAME', '').strip()]
            if len(images) > 1 or (named and np.ndim(named[0].data) == 2):
                for h in images:
                    nm = h.header.get('EXTNAME', '').strip().upper()
                    if nm:
                        stamps[nm] = np.array(h.data)
            elif images and np.ndim(images[0].data) == 3:
                cube, hdr = np.array(images[0].data), images[0].header
                names = [str(hdr.get(f'BAND{i + 1}', '')).strip().upper() for i in range(len(cube))]
                if all(names):
                    stamps = dict(zip(names, cube))
                elif len(cube) == len(want):
                    stamps = dict(zip(want, cube))
                else:
                    raise ValueError(f"{path}: the PSF cube has {len(cube)} bands without BANDn names; "
                                     f"need {len(want)} ({', '.join(band_names)}).")
            elif images and len(want) == 1:
                stamps[want[0]] = np.array(images[0].data)
            else:
                raise ValueError(f"{path}: no PSF found (expected one image extension per band, named by "
                                 "EXTNAME, or one 3D cube).")
    missing = [b for b in want if b not in stamps]
    if missing:
        raise ValueError(f"{path} has no PSF for band(s) {missing} (it has {sorted(stamps)}).")
    psf = np.stack([_psf_stamp(stamps[b], b, path) for b in want])
    fwhm = np.array([rm.gaussian_fwhm(p) for p in psf])
    return psf, fwhm


def write_psf_fits(path, psf, fwhm, band_names, n_stars=None, origin=''):
    """Write a PSF as FITS, one image extension per band (readable by load_psf)."""
    from astropy.io import fits
    hdus = [fits.PrimaryHDU()]
    if origin:
        hdus[0].header['ORIGIN'] = origin[:68]
    for b, p, w in zip(band_names, psf, fwhm):
        h = fits.ImageHDU(np.asarray(p, dtype=np.float32), name=str(b).upper())
        h.header['FWHM_PX'] = (float(w), 'Gaussian FWHM [px]')
        if n_stars is not None:
            h.header['NSTARS'] = (int(n_stars), 'stars in the median stack')
        hdus.append(h)
    fits.HDUList(hdus).writeto(path, overwrite=True)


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
# 4. Classes
# --------------------------------------------------------------------------
def thresholds(user=None):
    """DEFAULT_THRESHOLDS updated with the user's values (a dict; unknown
    names or non-numbers raise ValueError)."""
    th = dict(DEFAULT_THRESHOLDS)
    for k, v in (user or {}).items():
        if k not in th:
            raise ValueError(f"refine_thresholds: unknown name {k!r}; use {', '.join(th)}.")
        try:
            th[k] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"refine_thresholds[{k!r}] must be a number, not {v!r}.") from None
        if not np.isfinite(th[k]):
            raise ValueError(f"refine_thresholds[{k!r}] must be finite, not {v!r}.")
    return th


def _disturbed(score, err, tidal, light=None, th=None):
    """The fixed disturbance rule on one galaxy's measurements (NaN: False).
    ``light`` (x_A) is not measured for the companion; without it only the
    shape route counts, and only with a tidal structure. With it (the target),
    a strong asymmetry (shape >= disturb_shape_strong, or light >=
    disturb_light) needs no tidal structure. ``th``: thresholds (see thresholds())."""
    th = th or DEFAULT_THRESHOLDS
    score = np.nan_to_num(np.asarray(score, np.float64), nan=-np.inf)
    err = np.nan_to_num(np.asarray(err, np.float64), nan=np.inf)
    tidal = np.nan_to_num(np.asarray(tidal, np.float64), nan=-np.inf)
    asym = (score >= th['disturb_shape']) & (score >= th['disturb_nsigma'] * err)
    if light is not None:
        lopsided = np.nan_to_num(np.asarray(light, np.float64), nan=-np.inf) >= th['disturb_light']
        strong = lopsided | ((score >= th['disturb_shape_strong']) & (score >= th['disturb_nsigma'] * err))
        asym |= lopsided
        return (asym & (tidal >= th['disturb_tidal'])) | strong
    return asym & (tidal >= th['disturb_tidal'])


def classify(F, measured, th=None):
    """refined_label (index into CLASSES, -1 = not measured), refined_class,
    has_star and disturbance score of every galaxy, by fixed rules (no
    fitting, so a galaxy gets the same class whatever sample it is in).

    The galaxy class (disturbed or not, galaxy companion or not) is decided
    without the stars; a star only adds the _with_star suffix. A pair is
    disturbed when either galaxy is (the target, or its galaxy companion
    measured against its own noise twin: a bridge or tail can lie in either
    galaxy's segment). When the disturbance cannot be measured (fewer than
    10 usable pixel pairs, or the cutout could not be measured at all: too
    small, the target a trail, or the target lost to a star's mask), and no
    disturbed companion, the detection is an 'artefact' (in practice a
    satellite trail or a diffraction spike, not a galaxy). A cutout whose central object is itself a star is
    'galaxy_blend_with_star'; a galaxy inside the halo of a bright, spiked star (the star's visible halo
    reaches within HALO_REACH r50 of its half-light ellipse) is
    'in_star_halo', whatever its disturbance.
    The disturbance score is the larger excess of the two galaxies.
    ``th``: thresholds (see thresholds()); None = the defaults."""
    th = th or DEFAULT_THRESHOLDS
    col = lambda n: F[:, rm.FI[n]].astype(np.float64)
    t_score, c_score = col('x_A_shape'), col('c_x_A_shape')
    star = col('n_star_like') >= 1
    gal = col('f_has_gal_comp') == 1
    target_star = col('f_target_star') == 1
    in_halo = col('star_halo_reach') >= th['halo_reach']       # NaN (no spiked star): False
    dist_t = _disturbed(t_score, col('x_A_shape_err'), col('x_tidal_flux'), col('x_A'), th=th)
    dist_c = gal & _disturbed(c_score, col('c_x_A_shape_err'), col('c_x_tidal_flux'), th=th)
    dist = dist_t | dist_c
    known = np.isfinite(t_score) | dist_c
    base = np.where(dist, np.where(gal, 0, 1), np.where(gal, 2, 3))    # index into BASE_CLASSES
    label = np.where(measured & known, 2 * base + star, -1).astype(np.int32)
    label[measured & in_halo] = CLASSES.index('in_star_halo')
    label[measured & target_star] = CLASSES.index('galaxy_blend_with_star')
    cls = np.array([CLASSES[l] if l >= 0 else ARTEFACT for l in label], dtype='<U32')
    score = np.where(gal & np.isfinite(c_score), np.fmax(t_score, c_score), t_score)
    score[label < 0] = np.nan
    score[measured & target_star] = np.nan
    has_star = (((label >= 0) & (label < CLASSES.index('in_star_halo')) & star)
                | (label == CLASSES.index('in_star_halo')) | (measured & target_star))
    return label, cls, score, has_star


# --------------------------------------------------------------------------
# 5. Viewing aids
# --------------------------------------------------------------------------
def _lsb_stretch(v):
    """Faint-light stretch of VIS: log10(1 + I / sigma_1) with sigma_1 the
    1-sigma mask level, shown from 0 to its 95th percentile (dark on white)."""
    pos = v[v > 0]
    sig = pos.min() if pos.size else 1.0
    img = np.log10(1 + np.clip(v, 0, None) / sig)
    vmax = np.percentile(img[v > 0], 95) if pos.size else 1.0
    return img, max(float(vmax), 1e-3)


def _rgb_image(im, rgb_i):
    """Lupton asinh RGB composite, as in the main montages."""
    ch = [np.nan_to_num(np.asarray(im[k], np.float64)) * s for k, s in zip(rgb_i, (0.5, 0.7, 1.0))]
    return make_lupton_rgb(*ch, Q=10, stretch=1.8)


def _view_task(args):
    """Everything the two montages show for one galaxy: the RGB composite of
    the whole cutout, and - on a crop around the target and its galaxy
    companion - the faint-light VIS image and the light and shape residuals
    behind its asymmetries."""
    obj_id, tile, gx, gy, gr = args
    try:
        im = np.load(rm.cutout_path(_W['dir'], obj_id, tile), allow_pickle=True)
    except Exception:
        return None
    out = {'rgb': _rgb_image(im, _W['rgb_i'])}
    views = {}
    try:
        rm.measure_galaxy(im, _W['psf'], _W['fwhm'], _W['vis_i'], _W['red_i'], views=views)
    except Exception as e:
        print(f"refine montage: could not measure {obj_id}: {e}")
    vis = np.nan_to_num(np.asarray(im[_W['vis_i']], np.float64))
    H, W = vis.shape
    if 'own' in views and views['own'].any():
        ys, xs = np.nonzero(views['own'])
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        if np.isfinite(gx):                     # keep the galaxy companion in view
            y0, y1 = min(y0, gy - gr), max(y1, gy + gr)
            x0, x1 = min(x0, gx - gr), max(x1, gx + gr)
        cy, cx, h = (y0 + y1) / 2, (x0 + x1) / 2, max(y1 - y0, x1 - x0) / 2 + 4
        y0, y1 = int(max(np.floor(cy - h), 0)), int(min(np.ceil(cy + h) + 1, H))
        x0, x1 = int(max(np.floor(cx - h), 0)), int(min(np.ceil(cx + h) + 1, W))
    else:
        y0, y1, x0, x1 = 0, H, 0, W
    sl = (slice(y0, y1), slice(x0, x1))
    out['lsb'], out['lsb_max'] = _lsb_stretch(vis[sl])
    if 'own' in views and views['own'].any():
        out['seg'], out['seg_off'] = views['own'][sl], (y0, x0)   # the target's segment, drawn as an outline
    if 'own' in views:
        own, used = views['own'][sl], views['used'][sl]
        # Square-root stretch (sign kept), so residuals in the faint outer
        # parts show next to those of the bright core.
        L = views['light'][sl].astype(np.float64)
        L = np.where(used, np.sign(L) * np.sqrt(np.abs(L)), np.nan)
        lim = np.nanpercentile(np.abs(L[own & used]), 99) if (own & used).any() else 1.0
        out['light'], out['light_lim'] = L, max(float(lim), 1e-12)
        # Shape residual: symmetric outline grey, excess red, deficit blue;
        # pixels left out (other components or their partners) pale yellow.
        sh, B = views['shape'][sl], views['outline'][sl]
        rgb = np.ones(sh.shape + (3,))
        rgb[~used & (own | B)] = (1.0, 0.95, 0.75)
        rgb[used & B & (sh == 0)] = (0.75, 0.75, 0.75)
        rgb[sh > 0] = (0.84, 0.15, 0.16)
        rgb[sh < 0] = (0.13, 0.4, 0.75)
        out['shape'] = rgb
        out['centre'] = (views['cy'] - y0, views['cx'] - x0)
    return out


def _grid(fig, n, cols, per, pw, ph, gap, top, title_h):
    """Axes for n objects in rows of ``cols``, each object ``per`` panels of
    pw x ph inches, objects separated by ``gap`` inches."""
    Wf, Hf = fig.get_size_inches()
    axes = []
    for k in range(n):
        r, c = divmod(k, cols)
        x = gap / 2 + c * (per * pw + gap)
        y = Hf - top - (r + 1) * (ph + title_h)
        axes.append([fig.add_axes([(x + j * pw) / Wf, y / Hf, pw / Wf, ph / Hf]) for j in range(per)])
    return axes


def _montage_panel(path, title, df, results):
    """One panel: per galaxy RGB, faint-light VIS, light residual and shape
    residual side by side, MONTAGE_COLS galaxies per row."""
    n, cols = len(df), MONTAGE_COLS
    rows = int(np.ceil(n / cols))
    pw, gap, th, top = 2.2, 0.45, 0.5, 1.6
    fig = plt.figure(figsize=(cols * (4 * pw + gap), top + rows * (pw + th)))
    axes = _grid(fig, n, cols, 4, pw, pw, gap, top, th)
    for (a0, a1, a2, a3), r, res in zip(axes, df.itertuples(), results):
        for a in (a0, a1, a2, a3):
            a.set_xticks([]); a.set_yticks([])
        if res is None:
            continue
        a0.imshow(res['rgb'], origin='lower')
        if 'seg' in res:                        # the target's segment, on the RGB (whole cutout) and VIS crop
            (oy, ox), seg = res['seg_off'], res['seg'].astype(np.float32)
            ny, nx = seg.shape
            a0.contour(np.arange(ox, ox + nx), np.arange(oy, oy + ny), seg, levels=[0.5],
                       colors=SEG_COLOUR, linewidths=0.9)
        for x, y, rad, col in ((r.gx, r.gy, r.gr, 'yellow'), (r.sx, r.sy, r.sr, 'cyan')):
            if np.isfinite(x):
                a0.add_patch(Circle((x, y), rad, fill=False, color=col, lw=1.2))
        a0.set_title(f"{r.object_id}\nlight {r.light:.2f}  shape {r.shape:.2f}", fontsize=9, loc='left')
        a1.imshow(res['lsb'], cmap='gray_r', origin='lower', vmin=0, vmax=res['lsb_max'])
        if 'seg' in res:
            a1.contour(res['seg'].astype(np.float32), levels=[0.5], colors=SEG_COLOUR, linewidths=0.9)
        a1.set_title('VIS faint light', fontsize=8)
        if 'light' in res:
            a2.imshow(res['light'], cmap='RdBu_r', origin='lower', vmin=-res['light_lim'], vmax=res['light_lim'])
            a3.imshow(res['shape'], origin='lower', interpolation='nearest')
            for a in (a2, a3):
                a.plot(res['centre'][1], res['centre'][0], '+', color='lime', ms=7, mew=1.3)
        a2.set_title('light residual', fontsize=8)
        a3.set_title('shape residual', fontsize=8)
    fig.suptitle(f"{title}\n"
                 "1: RGB of the cutout (star circled cyan, galaxy companion yellow).   2: VIS, faint-light stretch "
                 "(crop around the target and its companion).   Magenta: outline of the target's segment.\n"
                 "3: light residual, the image minus its 180° rotation about the nucleus (+), square-root "
                 "stretch; red = excess, blue = deficit, white = left out.\n"
                 "4: shape residual, the 1σ outline against its rotation; red = outline with no rotated partner, "
                 "blue = rotated outline with no pixel, grey = symmetric, yellow = left out (other components).   "
                 "Titles: light and shape asymmetry above the noise twins'.",
                 fontsize=12, y=1 - 0.1 / fig.get_size_inches()[1])
    fig.savefig(path, dpi=70)
    plt.close(fig)


def make_montages(table, label, F, meta, run_number, path_model_dir, path_data_dir,
                  rgb_i, vis_i, red_i, psf, fwhm, workers, seed=42):
    """Montages in montage_<run>_refined/<class>/: MONTAGE_N galaxies of the
    class drawn at random (seeded), ordered by shape asymmetry, in panels
    <class>_<NN>.png of MONTAGE_PER_PANEL galaxies. Each galaxy is shown as
    its RGB cutout (star circled in cyan, galaxy companion in yellow), VIS
    with a faint-light stretch (both with the target's segment outlined), and the light and shape residuals behind its
    asymmetries (the target is measured again to draw them). ``meta`` None
    (an old catalogue without companion_circles) draws no circles."""
    root = os.path.join(path_model_dir, f'montage_{run_number}_refined')
    df = pd.DataFrame({'object_id': table['object_id'].to_numpy(), 'tile_index': table['tile_index'].to_numpy(),
                       'label': label, 'light': F[:, rm.FI['x_A']], 'shape': F[:, rm.FI['x_A_shape']]})
    if meta is None:
        meta = np.full((len(df), rm.N_META), np.nan)
    lab = np.maximum(label, 0)
    has_star = (((label >= 0) & (label < CLASSES.index('in_star_halo')) & (lab % 2 == 1))
                | (label == CLASSES.index('in_star_halo')))
    has_gal = (label >= 0) & np.isin(lab // 2, [0, 2])        # interacting, galaxy_blend
    for pre, cols, keep in (('s', (0, 1, 2), has_star), ('g', (3, 4, 5), has_gal)):
        df[pre + 'x'] = np.where(keep, meta[:, cols[0]], np.nan)
        df[pre + 'y'] = np.where(keep, meta[:, cols[1]], np.nan)
        # Circles drawn well outside the source, so bright stars' rings do not hide them.
        df[pre + 'r'] = np.fmax(meta[:, cols[2]] * 1.5, 6.0)
    _W['rgb_i'] = rgb_i
    with Pool(max(1, workers), initializer=_init_worker,
              initargs=(path_data_dir, vis_i, red_i, psf, fwhm, rgb_i)) as pool:
        for G, name in enumerate(CLASSES):
            part = df[df['label'] == G]
            if part.empty:
                continue
            sub = part.sample(n=min(MONTAGE_N, len(part)), random_state=seed)
            sub = sub.sort_values('shape', ascending=False, na_position='last')
            tasks = list(zip(sub['object_id'], sub['tile_index'], sub['gx'], sub['gy'], sub['gr']))
            results = list(tqdm(pool.imap(_view_task, tasks, chunksize=4), total=len(tasks),
                                desc=f"Refined montages: {name}"))
            d = os.path.join(root, name)
            os.makedirs(d, exist_ok=True)
            for old in glob.glob(os.path.join(d, f'{name}_*.png')):
                os.remove(old)
            n_pan = int(np.ceil(len(sub) / MONTAGE_PER_PANEL))
            for k in range(n_pan):
                sl = slice(k * MONTAGE_PER_PANEL, (k + 1) * MONTAGE_PER_PANEL)
                _montage_panel(os.path.join(d, f'{name}_{k + 1:02d}.png'),
                               f"{name} | {len(part)} galaxies, {len(sub)} random ones shown | panel {k + 1} of {n_pan}",
                               sub.iloc[sl], results[sl])
            del results
            gc.collect()


SUMMARY_FEATURES = ('n_components', 'n_star_like', 'n_galaxy_comp', 's_size_ratio', 's_ring_index',
                    's_spike_power', 's_n_flat', 'x_A', 'x_A_outer', 'x_A_shape', 'x_tidal_area',
                    'p_sep', 'p_flux_ratio', 'p_bridge', 'f_trail')


def plot_class_summary(F, label, path):
    present = [g for g in range(len(CLASSES)) if (label == g).any()]
    if not present:
        return
    cols = [rm.FI[n] for n in SUMMARY_FEATURES]
    sel = label >= 0
    med_all = np.nanmedian(F[sel][:, cols], axis=0)
    q = np.nanpercentile(F[sel][:, cols], [25, 75], axis=0)
    iqr = np.where((q[1] - q[0]) > 1e-9, q[1] - q[0], 1.0)
    M = np.array([np.nanmedian(F[label == g][:, cols], axis=0) for g in present])
    Z = np.clip((M - med_all) / iqr, -3, 3)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 3, 0.5 * len(present) + 2))
    ax.imshow(np.nan_to_num(Z), cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i in range(len(present)):
        for j in range(len(cols)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2g}", ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(SUMMARY_FEATURES, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels([f"{CLASSES[g]} (n={int((label == g).sum())})" for g in present], fontsize=9)
    ax.set_title('Median measurement per class (colour: distance from the overall median in IQR units)')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_disturbance(score, label, path, th=None):
    """Distribution of the disturbance score (measured with stars removed),
    with the shape threshold."""
    th = th or DEFAULT_THRESHOLDS
    sel = (label >= 0) & np.isfinite(score)
    if not sel.any():
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = score[sel]
    bins = np.linspace(min(np.percentile(x, 0.5), 0), max(np.percentile(x, 99.5), 2 * th['disturb_shape']), 120)
    ax.hist(x, bins=bins, color='grey', alpha=0.8)
    dist = label[sel] // 2 <= 1                       # interacting, interacting_single (+ star)
    ax.hist(x[dist], bins=bins, color='C3', alpha=0.8, label=f'disturbed ({100 * dist.mean():.1f}%)')
    ax.axvline(th['disturb_shape'], color='r', ls='--',
               label=f"shape threshold {th['disturb_shape']:g} (with >= {th['disturb_nsigma']:g}x the twins' "
                     f"spread, and tidal flux >= {th['disturb_tidal']:g}; or target shape >= "
                     f"{th['disturb_shape_strong']:g}; or target light asymmetry >= {th['disturb_light']:g})")
    ax.axvline(th['disturb_shape_strong'], color='r', ls=':')
    ax.set_xlabel('disturbance score: shape asymmetry minus that of the noise twin')
    ax.set_ylabel('galaxies')
    ax.legend()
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
# Settings that decide the measurements: if these and MEASURE_VERSION are
# unchanged, a rerun reuses the saved features.
MEASURE_KEYS = ('refine_clusters', 'source', 'n_marked', 'object_ids_sha256', 'vis_index', 'red_index',
                'constants', 'path_data_dir', 'psf_path')


def run_refine(path_model_dir, path_data_dir, run_number, refine_clusters, threads, catalog_path,
               id_col, available_bands, rgb_band_indices, mono_band_index, psf_path=None,
               montage_max_workers=24, user_thresholds=None):
    """Run the refinement on a finished run. Returns the output path.
    ``psf_path``: optional PSF file (FITS or .npz, see ``load_psf``).
    ``user_thresholds``: dict overriding DEFAULT_THRESHOLDS (see thresholds());
    changing them reuses the measurements and only redoes the classes."""
    th = thresholds(user_thresholds)
    if not refine_clusters:
        raise ValueError("refine_clusters is empty: list the cluster labels to refine.")
    vis_i = available_bands.index('VIS') if 'VIS' in available_bands else 0
    red_i = len(available_bands) - 1
    source, files = detect_source(path_model_dir, run_number)
    table, cat_files = collect_marked(source, files, path_model_dir, refine_clusters, catalog_path, id_col)
    n = len(table)
    print(f"model {run_number}: REFINING {n} galaxies of clusters {sorted(int(c) for c in refine_clusters)} "
          f"(run made in mode '{source}')")

    settings = {
        'version': VERSION, 'measure_version': MEASURE_VERSION, 'refine_clusters': sorted(int(c) for c in refine_clusters),
        'vis_index': vis_i, 'red_index': red_i, 'constants': _constants(),
        'thresholds': th, 'path_data_dir': os.path.abspath(path_data_dir),
        'psf_path': os.path.abspath(psf_path) if psf_path else None,
        'source': source, 'n_marked': n, 'object_ids_sha256': _sha(table['object_id']),
    }
    out_path = os.path.join(path_model_dir, f'final_morph_clust{run_number}_refined.npz')
    reuse = None
    if os.path.exists(out_path):
        try:
            with np.load(out_path, allow_pickle=True) as d:
                old = json.loads(str(d['refine_settings']))
        except Exception:
            old = None
        if old == settings:
            print(f"model {run_number}: refined catalogue is up to date ({out_path}); nothing to do.")
            return out_path
        # Same galaxies, data, PSF and measurement code: reuse the saved
        # measurements and only redo the classes (e.g. after a change of the
        # class rules), instead of measuring every cutout again.
        if old is not None:
            old_mv = old.get('measure_version', old.get('version'))
            if old_mv == MEASURE_VERSION and all(old.get(key) == settings[key] for key in MEASURE_KEYS):
                with np.load(out_path, allow_pickle=True) as d:
                    if list(d['feature_names'].astype(str)) == list(rm.FEATURE_NAMES) and \
                            np.array_equal(d['object_id'], table['object_id'].to_numpy()):
                        F_old = d['features'].astype(np.float64)
                        # Measured = has measurements (an artefact's cutout is all NaN),
                        # not refined_label >= 0, which also depends on the thresholds.
                        reuse = (F_old, np.isfinite(F_old).any(axis=1),
                                 d['companion_circles'] if 'companion_circles' in d.files else None)
                if reuse is not None:
                    print(f"model {run_number}: the measurements in {out_path} are still valid; "
                          "only the classes, plots and montages are redone.")
                    if reuse[2] is None:
                        print(f"model {run_number}: (that catalogue has no companion positions; the "
                              "montages are drawn without circles)")

    if reuse is None:
        work_dir = os.path.join(path_model_dir, f'_refine_work_{run_number}')
        marker = os.path.join(work_dir, 'WORK_SETTINGS.json')
        work_settings = {k: settings[k] for k in ('measure_version', 'source', 'n_marked', 'object_ids_sha256',
                                                  'vis_index', 'red_index', 'constants', 'path_data_dir',
                                                  'psf_path')}
        if os.path.exists(marker):
            with open(marker) as f:
                if json.load(f) != work_settings:
                    print(f"model {run_number}: settings changed; discarding old refinement work.")
                    shutil.rmtree(work_dir)
        os.makedirs(work_dir, exist_ok=True)
        with open(marker, 'w') as f:
            json.dump(work_settings, f, indent=2)

        # ---- PSF: the user's file, else built from the sample, else the default ----
        work_psf = os.path.join(work_dir, 'psf.npz')
        if psf_path:
            psf, fwhm = load_psf(psf_path, available_bands)
            psf_source = os.path.abspath(psf_path)
            print(f"model {run_number}: PSF read from {psf_path}; FWHM per band [px]: {np.round(fwhm, 2).tolist()}")
        elif os.path.exists(work_psf):
            with np.load(work_psf, allow_pickle=True) as d:
                psf, fwhm, psf_source = d['psf'], d['fwhm'], str(d['source'])
        else:
            why = None
            try:
                psf, fwhm, diag = build_psf(table, np.arange(n), path_data_dir, vis_i, red_i, len(available_bands),
                                            threads, PSF_SEED)
                if diag['n_used'] < PSF_MIN_STARS:
                    why = f"only {diag['n_used']} usable PSF stars (< {PSF_MIN_STARS})"
                else:
                    psf_source = 'built from the sample'
                    plot_psf_check(psf, fwhm, diag, available_bands,
                                   os.path.join(path_model_dir, f'refined_psf_check_model_{run_number}.png'))
            except RuntimeError as e:
                why = str(e)
            if why is not None:
                try:
                    psf, fwhm = load_psf(DEFAULT_PSF, available_bands)
                except (ValueError, OSError) as e:
                    raise RuntimeError(f"No PSF could be built from the sample ({why}), and the default Euclid "
                                       f"PSF cannot be used for these bands ({e}). Give a PSF file as "
                                       "refine_psf_path.") from None
                psf_source = 'default Euclid DR1 PSF ' + DEFAULT_PSF
                print(f"model {run_number}: WARNING: no PSF from the sample ({why}); using the default Euclid "
                      f"DR1 PSF shipped with the code ({DEFAULT_PSF}), valid for Euclid MER cutouts at "
                      f"0.1 arcsec/px. For other data set refine_psf_path to your own PSF (FITS).")
            np.savez(work_psf, psf=psf, fwhm=fwhm, source=psf_source)
        np.savez(os.path.join(path_model_dir, f'refined_psf_model_{run_number}.npz'), psf=psf, fwhm=fwhm,
                 bands=np.array(available_bands), source=psf_source)

        # ---- measurements ----
        F, META, measured = measure_all(table, work_dir, path_data_dir, vis_i, red_i, psf, fwhm, threads)
        print(f"model {run_number}: measured {int(measured.sum())} of {n} galaxies")
    else:
        work_dir = None
        F, measured, META = reuse
        with np.load(os.path.join(path_model_dir, f'refined_psf_model_{run_number}.npz'), allow_pickle=True) as d:
            psf, fwhm = d['psf'], d['fwhm']



    # ---- classes ----
    print(f"model {run_number}: class thresholds: " + ', '.join(f'{k}={v:g}' for k, v in th.items()))
    label, rclass, score, has_star = classify(F, measured, th)
    for c in CLASSES + (ARTEFACT,):
        k = int((rclass == c).sum())
        print(f"model {run_number}: {c}: {k} galaxies ({100 * k / max(n, 1):.1f}%)")
    print(f"model {run_number}: with a star blended in: {int(has_star.sum())} galaxies "
          f"({100 * has_star.sum() / max(n, 1):.1f}%)")

    # ---- viewing aids ----
    plot_class_summary(F, label, os.path.join(path_model_dir, f'refined_class_summary_model_{run_number}.png'))
    plot_disturbance(score, label, os.path.join(path_model_dir, f'refined_disturbance_model_{run_number}.png'), th)
    make_montages(table, label, F, META, run_number, path_model_dir, path_data_dir,
                  rgb_band_indices, vis_i, red_i, psf, fwhm, min(threads, montage_max_workers or threads))

    # ---- the data product ----
    arrays = {'object_id': table['object_id'].to_numpy(), 'orig_label': table['orig_label'].to_numpy(np.int32),
              'refined_label': label, 'refined_class': rclass, 'has_star': has_star,
              'disturbance_score': score.astype(np.float32), 'features': F.astype(np.float32),
              'feature_names': np.array(rm.FEATURE_NAMES)}
    if META is not None:
        arrays['companion_circles'] = np.asarray(META, np.float32)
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

    if work_dir is not None:
        shutil.rmtree(work_dir, ignore_errors=True)
    gc.collect()
    return out_path
