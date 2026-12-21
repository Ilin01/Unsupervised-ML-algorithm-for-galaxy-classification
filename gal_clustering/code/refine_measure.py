"""
Image measurements for the blend / interaction refinement (``mode='refine'``).

Every marked galaxy is described by one fixed-length vector of image
measurements that separate three situations the main clustering mixes up:

* a star overlapping the galaxy ("star blend");
* another galaxy next to it, with no visible sign of interaction (a chance
  projection, or a pair that has not started to distort yet);
* an interacting system: tails, bridges, one-sided distortion, or a merger
  remnant with tidal debris.

Only the cutout is used (no catalogue information). The cutouts are assumed to
be masked at 1 sigma on VIS (``deblend_objects.py``): pixels outside the
central connected region are 0, so every companion in a cutout touches the
target at that level, and the lowest VIS value inside the mask equals the
noise sigma (sky-subtracted images).

Per galaxy (``measure_galaxy``)
-------------------------------
1. Noise sigma = lowest VIS value inside the mask. Mask cleaned of single-pixel
   spurs (a pixel needs >= 3 of its 8 neighbours in the mask), holes filled,
   islands < 5 px removed.
2. Components: VIS smoothed by a 1.5 px Gaussian, sources detected at 5 times
   the smoothed image's noise (~0.94 sigma raw; >= 5 px) and split with ``photutils`` ``deblend_sources``; every masked
   pixel is then given to a component by a watershed. The component at the
   cutout centre is the target. Very thin, long companions (axis ratio < 0.1,
   >= 30 px) are trails and leave the mask (flag f_trail). Touching components whose fainter peak rises
   less than 50% above the saddle between them are merged (arms, knots, disc
   pieces), unless it is a compact bump >= 10 sigma above the saddle (a star or
   nucleus on a galaxy). Components under one PSF area (15 px) or with an
   integrated S/N < 10 are edge-noise fragments and join their neighbour.
   A component inside the target's r80 ellipse
   holding < 5% of the target flux is a clump of the target, not a companion.
3. Star test of each companion (up to 6 brightest), against the empirical PSF:
   size_ratio, psf_likeness, core_conc, spike_power, ring_index, n_flat, colour.
   The star block describes the brightest companion that passed the test, or
   else the most point-like one.
   Companions that look like stars have their PSF model subtracted.
4. Target measurements, with every companion excluded symmetrically (a pixel
   counts only if it and its 180-degree partner both belong to the target or
   to the empty background): rotational, outer and shape asymmetry, tidal
   structures in the non-symmetric residual I - I_rot, lopsidedness, centre
   shift. The same asymmetry and tidal measurements of the target's symmetric
   noise twin (``noise_twin``) are subtracted (x_ features), so noise and the
   ragged 1-sigma mask edge do not count as disturbance at any size or S/N.
5. Pair measurements for the galaxy companion with the largest tidal index
   Theta = log10(F_c/F_t) - 3 log10(d/r50_t): bridge light compared with the
   sum of the two galaxies' mirrored profiles, distortion aligned with the
   companion, both galaxies' asymmetries, colour difference.

The PSF (one 25x25 stamp per band) is built from the data by
``build_empirical_psf`` from bright, compact, unsaturated companions.
"""
import os
import zlib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import minimize
from skimage.segmentation import watershed
from photutils.segmentation import detect_sources, deblend_sources, SegmentationImage

# ---- tunable constants (all in pixels or units of the noise sigma) ----
SMOOTH = 1.5              # Gaussian sigma (px) applied to VIS before detection
DET_NSIGMA = 5.0          # detection threshold, in units of the noise of the SMOOTHED image
                          # (sigma / (2 sqrt(pi) SMOOTH) ~ 0.19 sigma: 5 -> ~0.94 sigma raw), so faint,
                          # extended companions (dwarfs, distant galaxies) are found
DET_NPIX = 5              # minimum source area
DEBLEND_NLEVELS = 32
SAT_DEBLEND_CONTRAST = 0.001  # a segment holding a saturated star (or a peak above SAT_DEBLEND_SNR,
SAT_DEBLEND_SNR = 5000.0      # e.g. a star cut by the cutout edge): its flux dwarfs any galaxy in it
TARGET_DEBLEND_CONTRAST = 0.002  # the central segment is deblended again this finely (neighbours inside it)
DEBLEND_CONTRAST = 0.03   # smaller = split more aggressively (0.005 cuts spiral arms into pieces)
FRAG_MIN_NPIX = 15        # smaller components (about one PSF area), or ones whose integrated
FRAG_MIN_SNR = 10.0       # S/N (flux / (sigma sqrt(npix))) is below this, are edge-noise fragments
CLUMP_FLUX_FRAC = 0.05    # companions inside the target's r80 below this flux fraction are clumps
TRAIL_Q_MAX = 0.1         # satellite / cosmic-ray trails: companions thinner than this axis ratio
TRAIL_THIN = 4            # trails inside the mask: pieces that vanish under an opening of this radius (px) ...
TRAIL_LINE_Q = 0.12       # ... straight (pixel axis ratio below this), uniformly bright, at least
                          # TRAIL_MIN_LEN long and not pointing at a bright star (a spike) are
                          # extended along their line across the cutout
TRAIL_MIN_LEN = 30        # and at least this long (px, ~15 VIS FWHM) are removed as artefacts (trails measured:
                          # q 0.03-0.06, 100-300 px; thin edge-on galaxies q >= 0.19)
SADDLE_MIN_CONTRAST = 0.5 # neighbouring components whose fainter peak rises less than this fraction
                          # above the saddle between them are one object (arm, knot, disc piece);
                          # measured: pieces of one galaxy 0.04-0.49, real companions 0.55-0.99
BUMP_MIN_SNR = 10.0       # ... unless the fainter one is a compact bump (a star or nucleus on top of
BRIGHT_PEAK_RATIO = 30.0  # ... nor is a source with its own peak next to a neighbour this many times
                          # brighter or saturated (a galaxy seen through a bright star's halo or spike)
BUMP_MAX_AREA = 30        # the galaxy): >= this many sigma above the saddle, with a half-maximum
                          # area (above the saddle) of at most this many pixels
MAX_STAR_TESTS = 6        # star test on the N brightest companions
PSF_HALF = 12             # PSF / star-test stamps are (2*PSF_HALF+1)^2 = 25x25 px
STAR_SIZE_MAX = 1.3       # provisional star: size_ratio below this ...
STAR_RING_MIN = 0.7       # ... and ring_index in [STAR_RING_MIN, STAR_RING_MAX]: a star's VIS/NIR
STAR_RING_MAX = 1.8       # width ratio follows the PSF's (clean stars: 0.9-1.6; compact sources
                          # whose NIR light is mixed with the host galaxy's give 3-5)
STAR_CORE_MIN = 0.85      # ... and core concentration >= this fraction of the PSF's own
STAR_NFLAT_MIN = 5        # or a flat (saturated) core of at least this many pixels (or of
                          # STAR_NFLAT_BRIGHT when the companion is >= STAR_BRIGHT_RATIO x the target's
                          # flux: broad cores of bright galaxies also have 3-4 near-peak pixels)
STAR_NFLAT_BRIGHT = 3
STAR_BRIGHT_RATIO = 2.0   # bright point source: >= this x the target's flux, peak >= SAT_MIN_SNR,
STAR_BRIGHT_SIZE = 1.15   # size_ratio below this and core_conc >= STAR_BRIGHT_CORE (any ring index:
STAR_BRIGHT_CORE = 0.6    # a bright star's wide NIR wings push it far above a faint star's)
SAT_FLAT_SNR = 1000.0     # a flat core counts as saturation only above this peak (or if blanked)
SAT_MIN_SNR = 100         # ... counted only for peaks this far above the noise (saturation needs a bright source)
RING_MIN_SNR = 10.0       # ring_index only for companions with peak >= this * sigma
# Bright stars. Saturated cores are blanked (0) in the cutouts: a hole inside the
# mask whose rim is this bright is a saturated core and is filled with the rim's
# maximum (a flat top), so the star is found and passes the flat-core test.
SAT_RING_NSIGMA = 50.0
TARGET_STAR_SNR = 1000.0         # the target itself is a star: a saturated core this bright ...
TARGET_STAR_SNR_UNSAT = 20000.0  # ... or an unresolved point source this bright (compact dwarfs and
                                 # high-z galaxies reach a few thousand)
HALO_SNR = 100.0          # stars at least this bright (peak / sigma) get their halo and spikes masked
HALO_LEVEL = 2.0          # halo radius: where the 20th percentile of the light around the star drops below this (sigma)
HALO_END_RINGS = 3        # ... for this many 1-px rings in a row (a blank image border near the star fills small rings)
HALO_RING_FILL = 0.8      # halo profile: a ring's median is measured only where this fraction is inside the mask
HALO_FIT_RINGS = 8        # ... and beyond, a power law fitted to the outer this many measured rings
SPIKE_SNR = 1000.0        # spikes are searched around stars at least this bright
SPIKE_CONTRAST = 0.25     # a spike: angle bin brighter than its neighbourhood by this (in log10(1 + I/sigma))
SPIKE_HALF_WIDTH = 2.5    # spike mask half-width (px), growing by 3% of the distance from the star
SPIKE_REFINE_STEP = 0.25  # spike directions refined to this (deg) along the whole spike
SPIKE_SEEN_NSIGMA = 3.0   # a spike shows on the target: its axis is this many sigma (of the medians) ...
SPIKE_SEEN_FRAC = 0.1     # ... and this fraction above the target's light just beside it
SPIKE_FILL_STEP = 2.0     # spike visibility on the target: cross-sections this long (px) along the spike
STAR_SIDE_HALF_ANGLE = np.radians(45.0)  # star-facing sector (star_side_beyond) and its mirror on the far side
STAR_SIDE_MARGIN = 2.0    # px beyond the far side's extent before star-side pixels go to the star
SPIKE_EDGE_PCT = 60.0     # the galaxy's edge under a spike: this percentile of its outline's elliptical radius away from spikes
SPIKE_WING_WIDEN = 2.5    # a cut-off piece mostly within this many spike-mask widths of a spike is its wing
TRAIL_CENTRE_TOL = 6.0    # px: with a trail painted out, the target must reach this close to the cutout centre
TRAIL_PAINT_WIDEN = 2.0   # px added on each side of a trail's measured width when it is painted out (its faint wings)
TRAIL_PAINT_GAP = 1.5     # px beyond the painted band where the light painted under it is taken from
PIECE_PEAK_NSIGMA = 1.0   # a piece cut off the target by a star's mask peaks this far (sigma) above its cut edge: another galaxy
FRAG_PEAK_TOL = 3.0       # a companion touching a bright star whose peak is within this (px) of its
                          # point nearest the star is a piece of the star's halo or spike
TIDAL_SMOOTH = 2.0        # Gaussian smoothing of the residual for tidal structures
TIDAL_NSIGMA = 3.0
TIDAL_MIN_AREA = 20       # px, and at least TIDAL_MIN_FRAC of the target area
TIDAL_MIN_FRAC = 0.02
SHAPE_SMOOTH = 1.0        # shape asymmetry: outline of the target's light smoothed by this (px) ...
SHAPE_LEVEL = 0.7         # ... at this many sigma: 1-px noise tendrils of the 1-sigma mask fall below
                          # it (~0.4 sigma after smoothing), tails >= 2 px wide at >= 1 sigma stay
TWIN_N = 5                # noise twins per galaxy (see noise_twin): their mean is subtracted,
                          # their spread is the uncertainty (x_A_shape_err)
NUCLEUS_SMOOTH = 1.0      # asymmetry centre: the nucleus, found on the target's light smoothed by this (px).
                          # Not the centre that minimises A: that moves towards excess light on one
                          # side and hides a lopsided disc around an off-centre bulge.
NUCLEUS_CORE = 3.0        # ... refined within +/- 1 px so the light within this radius (px, or r50/4) is most symmetric
SUBPIXEL_STEP = 0.05      # ... and to this (px) by shifting the image with cubic interpolation
SHAPE_CENTRE_SEARCH = 8   # shape_asymmetry() without a centre (for comparison only): searched +/- this
                          # many half-pixel steps around the outline's centroid

# Names of the measurement vector, in order. The prefix says which block a
# feature belongs to: n_ counts, t_ target alone, s_ most star-like companion,
# p_ chosen galaxy companion (pair), f_ flags, x_ target measurements minus
# those of its symmetric noise twin.
FEATURE_NAMES = (
    'n_components', 'n_star_like', 'n_galaxy_comp',
    't_A', 't_A_outer', 't_A_shape', 't_excl_frac', 't_tidal_area', 't_tidal_flux',
    't_tidal_elong', 't_tidal_length', 't_a1', 't_shift',
    's_size_ratio', 's_psf_likeness', 's_core_conc', 's_spike_power', 's_ring_index',
    's_n_flat', 's_colour', 's_sep', 's_flux_ratio',
    'p_sep', 'p_flux_ratio', 'p_theta', 'p_bridge', 'p_a1_align', 'p_a2_align',
    'p_shift_par', 'p_A_max', 'p_A_shape_max', 'p_dcolour',
    'f_has_companion', 'f_has_gal_comp', 'f_ring_measured', 'f_asym_ok', 'f_trail',
    # Excess over the galaxy's symmetric noise twin (what noise and the 1-sigma
    # mask edge alone would give): the disturbance measurements.
    'x_A', 'x_A_outer', 'x_A_shape', 'x_tidal_area', 'x_tidal_flux',
    't_tidal_reach', 'x_A_shape_err',
    # The same disturbance measurements for the pair's galaxy companion (an
    # interaction may show on either galaxy, e.g. a bridge in the companion's
    # segment), against its own noise twin.
    'c_x_A_shape', 'c_x_A_shape_err', 'c_x_tidal_flux',
    # Bright stars: saturated cores filled, target itself a star, fraction of
    # the target's pixels given to a star's halo or spikes.
    'n_sat_cores', 'f_target_star', 'f_star_masked',
    # How far the visible halo of a spiked star (peak >= SPIKE_SNR, halo
    # larger than the target; the halo ends where less than half of the ring
    # around the star is above the 1-sigma mask) reaches towards the target,
    # in units of the target's r50: >= 0 means the halo reaches the target's
    # half-light ellipse. NaN: no such star.
    'star_halo_reach',
)
N_FEATURES = len(FEATURE_NAMES)
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
# Extra per-galaxy numbers kept only for the montages (circle the companion):
# x, y, radius of the star-block companion and of the pair-block companion.
N_META = 6


def cutout_path(path_data_dir, obj_id, tile_id):
    """Same lookup as the patch extractor: tile_<t>/<id>.npy, else <id>.npy."""
    if isinstance(tile_id, (float, np.floating)) and np.isfinite(tile_id) and float(tile_id).is_integer():
        tile_id = int(tile_id)              # 102006993.0 -> tile_102006993
    if tile_id is not None and not pd.isna(tile_id):
        p = os.path.join(path_data_dir, f"tile_{tile_id}", f"{obj_id}.npy")
        if os.path.exists(p):
            return p
    return os.path.join(path_data_dir, f"{obj_id}.npy")


# --------------------------------------------------------------------------
# Small image helpers
# --------------------------------------------------------------------------
def noise_sigma(vis, mask):
    """Noise sigma: the lowest VIS value inside the 1-sigma mask."""
    vals = vis[mask]
    s = float(vals.min()) if vals.size else np.nan
    if not np.isfinite(s) or s <= 0:
        # Fallback: neighbouring-pixel differences inside the mask.
        d = (vis[:, 1:] - vis[:, :-1])[mask[:, 1:] & mask[:, :-1]]
        s = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) if d.size else np.nan
    return s


def clean_mask(mask):
    """Remove one-pixel spurs and tiny islands from the speckled mask edge,
    keeping structures at least 2 px wide (thin tails survive)."""
    m = mask.copy()
    nb = ndimage.convolve(m.astype(np.int16), np.ones((3, 3), np.int16), mode='constant') - m
    m &= nb >= 3
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, np.arange(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(sizes >= 5))
    return m


def stamp(img, cy, cx, half=PSF_HALF, fill=np.nan):
    """(2*half+1)^2 stamp centred on integer pixel (cy, cx); outside -> fill."""
    H, W = img.shape
    out = np.full((2 * half + 1, 2 * half + 1), fill, dtype=np.float64)
    y0, y1 = cy - half, cy + half + 1
    x0, x1 = cx - half, cx + half + 1
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, H), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def gaussian_fwhm(st):
    """FWHM (px) of a circular 2D Gaussian + constant fitted to a stamp
    (NaN pixels ignored). Used for the PSF and the stellar-locus selection."""
    n = st.shape[0]
    yy, xx = np.indices(st.shape) - n // 2
    ok = np.isfinite(st)
    if ok.sum() < 20:
        return np.nan
    v, y, x = st[ok], yy[ok], xx[ok]

    def cost(p):
        dy, dx, s = p
        s = max(s, 0.3)
        g = np.exp(-((y - dy) ** 2 + (x - dx) ** 2) / (2 * s * s))
        A = np.stack([g, np.ones_like(g)], 1)
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = v - A @ c
        return r @ r
    res = minimize(cost, (0.0, 0.0, 1.0), method='Nelder-Mead',
                   options={'xatol': 0.01, 'fatol': 1e-12, 'maxfev': 300})
    return 2.3548 * max(res.x[2], 0.3)


def _psf_model(psf, dy, dx, s):
    """PSF broadened by a Gaussian of sigma s (px) and shifted by (dy, dx)."""
    k = psf if s <= 0.05 else ndimage.gaussian_filter(psf, s, mode='constant')
    if dy or dx:
        k = ndimage.shift(k, (dy, dx), order=1, mode='constant')
    return k


def fit_point_extended(data, w, psf, extended):
    """Fit flux * PSF(shifted [, broadened]) + plane to a stamp.

    ``w`` are weights (0 = ignore pixel). The flux and the plane are solved
    linearly for every trial shift / width, so the optimiser only searches
    2 (point) or 3 (extended) parameters. Returns (chi2, dof, params, coef).
    """
    n = data.shape[0]
    yy, xx = np.indices(data.shape) - n // 2
    sel = w > 0
    if sel.sum() < 15:
        return np.nan, 0, None, None
    sw = np.sqrt(w[sel])
    b = data[sel] * sw
    one, xs, ys = np.ones(sel.sum()), xx[sel] / n, yy[sel] / n

    def solve(p):
        dy, dx = np.clip(p[0], -2, 2), np.clip(p[1], -2, 2)
        s = float(np.clip(p[2], 0, 8)) if extended else 0.0
        k = _psf_model(psf, dy, dx, s)[sel]
        A = np.stack([k, one, xs, ys], 1) * sw[:, None]
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
        r = b - A @ c
        return r @ r, c, (dy, dx, s)
    x0 = (0.0, 0.0, 1.0) if extended else (0.0, 0.0)
    res = minimize(lambda p: solve(p)[0], x0, method='Nelder-Mead',
                   options={'xatol': 0.02, 'fatol': 1e-9, 'maxfev': 200})
    chi2, coef, params = solve(res.x)
    dof = max(int(sel.sum()) - (7 if extended else 6), 1)
    return chi2, dof, params, coef


def spike_power(img, valid, cy, cx, r_in, r_out):
    """Strength of diffraction spikes around (cy, cx).

    Pixels in the ring r_in..r_out are divided by the median at their radius
    (removing the radial fall-off), averaged in 72 angle bins, and the m = 0..2
    Fourier terms (smooth galaxy light on one side) are removed. The result is
    the largest remaining amplitude for m = 4..12 (Euclid's three struts give
    six spikes, but the exact pattern is not assumed)."""
    H, W = img.shape
    r_out = int(np.ceil(r_out))
    y0, y1, x0, x1 = max(cy - r_out, 0), min(cy + r_out + 1, H), max(cx - r_out, 0), min(cx + r_out + 1, W)
    sub, ok = img[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    yy, xx = np.indices(sub.shape)
    yy, xx = yy + y0 - cy, xx + x0 - cx
    r = np.hypot(yy, xx)
    sel = ok & (r >= r_in) & (r < r_out)
    if sel.sum() < 50:
        return np.nan
    rb = r[sel].astype(int)
    v = sub[sel]
    med = np.zeros(rb.max() + 1)
    for k in np.unique(rb):
        med[k] = np.median(v[rb == k])
    good = med[rb] > 0
    if good.sum() < 50:
        return np.nan
    v = v[good] / med[rb[good]]
    th = np.arctan2(yy[sel][good], xx[sel][good])
    tb = ((th + np.pi) / (2 * np.pi) * 72).astype(int) % 72
    cnt = np.bincount(tb, minlength=72)
    prof = np.where(cnt > 0, np.bincount(tb, v, minlength=72) / np.maximum(cnt, 1), np.nan)
    if np.isnan(prof).mean() > 0.3:
        return np.nan
    prof = np.where(np.isnan(prof), np.nanmean(prof), prof)
    F = np.fft.rfft(prof - prof.mean()) / 36.0
    F[:3] = 0
    return float(np.max(np.abs(F[4:13])) / max(prof.mean(), 1e-6))


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
def _moments(img, sel, yy, xx):
    """Flux, centroid, axis ratio q and position angle of the light in ``sel``."""
    v = np.clip(img[sel], 0, None)
    F = v.sum()
    if F <= 0:
        return 0.0, np.nan, np.nan, 1.0, 0.0
    cy, cx = (v * yy[sel]).sum() / F, (v * xx[sel]).sum() / F
    dy, dx = yy[sel] - cy, xx[sel] - cx
    myy, mxx, mxy = (v * dy * dy).sum() / F, (v * dx * dx).sum() / F, (v * dx * dy).sum() / F
    t1, t2 = (mxx + myy) / 2, np.sqrt(((mxx - myy) / 2) ** 2 + mxy ** 2)
    q = np.sqrt(max(t1 - t2, 1e-6) / max(t1 + t2, 1e-6))
    pa = 0.5 * np.arctan2(2 * mxy, mxx - myy)
    return float(F), float(cy), float(cx), float(q), float(pa)


def _ell_radius(yy, xx, cy, cx, q, pa):
    """Elliptical radius (semi-major axis units) about (cy, cx)."""
    dx, dy = xx - cx, yy - cy
    c, s = np.cos(pa), np.sin(pa)
    a = dx * c + dy * s
    b = -dx * s + dy * c
    return np.sqrt(a * a + (b / max(q, 0.05)) ** 2)


def _growth_radii(img, sel, r):
    """Radii enclosing 50% and 80% of the light in ``sel`` (radius map r)."""
    v = np.clip(img[sel], 0, None)
    if v.sum() <= 0:
        return 1.0, 1.0
    o = np.argsort(r[sel])
    cs = np.cumsum(v[o]) / v.sum()
    rs = r[sel][o]
    r50 = rs[min(np.searchsorted(cs, 0.5), len(rs) - 1)]
    r80 = rs[min(np.searchsorted(cs, 0.8), len(rs) - 1)]
    return max(float(r50), 0.5), max(float(r80), 1.0)


def _saddles(sm, labels):
    """Saddle level of every pair of touching components: the highest value,
    along their shared border, of the lower of the two adjacent pixels."""
    out = {}
    for s1, s2 in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),     # left-right
                   ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):    # up-down
        a, b, sa, sb = labels[s1], labels[s2], sm[s1], sm[s2]
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        v = np.minimum(sa[m], sb[m])
        for x, y, w in zip(lo.tolist(), hi.tolist(), v.tolist()):
            if w > out.get((x, y), -np.inf):
                out[(x, y)] = w
    return out


def _merge_low_contrast(sm, labels, t, sigma, sat=None):
    """Merge touching components separated only by a shallow saddle.

    For each touching pair the contrast is (fainter peak - saddle) / fainter
    peak on the smoothed image. A separate galaxy or nucleus has a deep dip
    between it and its neighbour; a spiral arm, star-forming knot or piece of
    a disc barely rises above the light around it. The lowest-contrast pair
    is merged (fainter into brighter, the target keeping its label) until all
    pairs are above SADDLE_MIN_CONTRAST.

    A compact, significant bump is never merged: a star or a nucleus seen on
    top of a bright galaxy has a high saddle (the galaxy's light) and so a low
    contrast, but unlike an arm piece it is PSF-sized. Nor is a source with
    its own significant peak next to a saturated or BRIGHT_PEAK_RATIO times
    brighter neighbour: a galaxy seen through a bright star's halo or spike."""
    ids = [int(k) for k in np.unique(labels[labels > 0])]
    peak = {k: float(sm[labels == k].max()) for k in ids}
    has_sat = {k: bool(sat is not None and sat[labels == k].any()) for k in ids}
    keep_pairs = set()
    while True:
        best = None
        for (a, b), s in _saddles(sm, labels).items():
            f = min(peak[a], peak[b])
            if f <= 0 or (a, b) in keep_pairs:
                continue
            c = (f - s) / f
            if c >= SADDLE_MIN_CONTRAST:
                continue
            faint = a if peak[a] <= peak[b] else b
            bright_ = b if faint == a else a
            if f - s >= BUMP_MIN_SNR * sigma and not has_sat[faint] and \
                    (has_sat[bright_] or peak[bright_] >= BRIGHT_PEAK_RATIO * f):
                keep_pairs.add((a, b))
                continue
            if faint != t and f - s >= BUMP_MIN_SNR * sigma:
                own = labels == faint
                if np.count_nonzero(own & (sm >= s + 0.5 * (f - s))) <= BUMP_MAX_AREA:
                    keep_pairs.add((a, b))
                    continue
            if best is None or c < best[0]:
                best = (c, a, b)
        if best is None:
            return labels
        _, a, b = best
        keep, drop = (a, b) if peak[a] >= peak[b] else (b, a)
        if drop == t:
            keep, drop = drop, keep
        labels[labels == drop] = keep
        peak[keep] = max(peak[keep], peak.pop(drop))
        has_sat[keep] = has_sat[keep] or has_sat.pop(drop)


def _remove_trails(vis, labels, t, yy, xx):
    """Set very thin, long companions (trails) to background; returns how many."""
    n = 0
    for k in np.unique(labels[labels > 0]):
        if k == t:
            continue
        sel = labels == k
        if sel.sum() < TRAIL_MIN_LEN:
            continue
        F_, cy_, cx_, q_, pa_ = _moments(vis, sel, yy, xx)
        if q_ >= TRAIL_Q_MAX:
            continue
        u = (xx[sel] - cx_) * np.cos(pa_) + (yy[sel] - cy_) * np.sin(pa_)
        if u.max() - u.min() >= TRAIL_MIN_LEN:
            labels[sel] = 0
            n += 1
    return n


def trail_lines(vis, mask_c, sigma):
    """Satellite and cosmic-ray trails that touch or cross sources (and so
    are not separate thin components). Thin structures are what an opening
    of radius TRAIL_THIN removes from the mask; a piece that is long (>=
    TRAIL_MIN_LEN px), straight (pixel axis ratio < TRAIL_LINE_Q, scatter
    across <= 2 px) and evenly bright along its length (a galaxy peaks in the
    middle) is a trail, unless its line passes a very bright peak (a star's
    diffraction spike). Returns a map of the pixels along each trail's line,
    across the whole cutout, the number of trails and each trail's line
    (cy, cx, uy, ux, half_width)."""
    H, W = vis.shape
    disk = np.hypot(*np.mgrid[-TRAIL_THIN:TRAIL_THIN + 1, -TRAIL_THIN:TRAIL_THIN + 1]) <= TRAIL_THIN
    thin = mask_c & ~ndimage.binary_opening(mask_c, structure=disk)
    lab, n = ndimage.label(thin, structure=np.ones((3, 3)))
    line = np.zeros(vis.shape, bool)
    if n == 0:
        return line, 0, []
    yy, xx = np.indices(vis.shape)
    bright = np.argwhere(vis >= SPIKE_SNR * sigma)
    n_tr, geom = 0, []
    for j, sl in enumerate(ndimage.find_objects(lab), start=1):
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < TRAIL_MIN_LEN:
            continue
        Y, X = np.nonzero(lab[sl] == j)
        Y = Y + sl[0].start; X = X + sl[1].start
        if len(Y) < 20:
            continue
        cy, cx = Y.mean(), X.mean()
        ev, evec = np.linalg.eigh(np.cov(np.vstack([Y - cy, X - cx])))
        if ev[1] <= 0 or np.sqrt(max(ev[0], 0) / ev[1]) >= TRAIL_LINE_Q:
            continue
        uy, ux = evec[:, 1]
        along = (Y - cy) * uy + (X - cx) * ux
        perp = -(Y - cy) * ux + (X - cx) * uy
        if along.max() - along.min() < TRAIL_MIN_LEN or perp.std() > 2.0:
            continue
        # Evenly bright: most 5-px stretches hold at least 30% of the brightest one's light.
        v = vis[Y, X]
        b = ((along - along.min()) // 5).astype(int)
        med = np.array([np.median(v[b == q]) for q in np.unique(b)])
        if med.max() <= 0 or np.mean(med >= 0.3 * med.max()) < 0.6:
            continue
        if len(bright):
            pb = np.abs(-(bright[:, 0] - cy) * ux + (bright[:, 1] - cx) * uy)
            if (pb <= 3).any():
                continue
        half_w = np.percentile(np.abs(perp), 95) + 1.5
        line |= np.abs(-(yy - cy) * ux + (xx - cx) * uy) <= half_w
        n_tr += 1
        geom.append((cy, cx, uy, ux, half_w))
    return line & mask_c, n_tr, geom


def paint_out_trails(vis, geom, sigma):
    """Replace the pixels under each trail (widened by TRAIL_PAINT_WIDEN for
    its faint wings) by the mean of the image just beyond it on its two sides
    (along the perpendicular), so the galaxy's own light bridges the trail
    and the background (0 outside the mask) stays background. In place.
    Returns the painted pixels and those of them to drop from the mask: a
    painted pixel stays in it only where the light on both sides is above
    the 1-sigma mask level (inside a source), so no stub of the trail is
    left sticking out of the galaxy's edge."""
    yy, xx = np.indices(vis.shape)
    H, W = vis.shape
    painted = np.zeros(vis.shape, bool)
    drop = np.zeros(vis.shape, bool)
    for cy, cx, uy, ux, hw in geom:
        hw = hw + TRAIL_PAINT_WIDEN
        perp = -(yy - cy) * ux + (xx - cx) * uy
        band = np.abs(perp) <= hw
        Y, X = np.nonzero(band)
        p = perp[band]
        vals, cnt, lo = np.zeros(len(Y)), np.zeros(len(Y)), np.full(len(Y), np.inf)
        src = vis.copy()
        for side in (-1.0, 1.0):
            d = side * (hw + TRAIL_PAINT_GAP) - p          # move along the normal (-ux, uy)
            sy, sx = Y - d * ux, X + d * uy
            ok = (sy >= 0) & (sy <= H - 1) & (sx >= 0) & (sx <= W - 1)
            v = ndimage.map_coordinates(src, [np.clip(sy, 0, H - 1), np.clip(sx, 0, W - 1)], order=1)
            vals += np.where(ok, v, 0.0)
            cnt += ok
            lo = np.minimum(lo, np.where(ok, v, 0.0))
        vis[Y, X] = np.where(cnt > 0, vals / np.maximum(cnt, 1), 0.0)
        painted |= band
        drop[Y[lo < sigma], X[lo < sigma]] = True
    return painted, drop


def find_components(vis, mask_c, sigma, trails=None, sat=None):
    """Split the masked VIS image into components.

    Returns (labels, comps, target_label): labels is an int map (0 = outside
    the mask), comps a dict label -> properties.
    """
    sm = ndimage.gaussian_filter(vis, SMOOTH)
    sm[~mask_c] = 0.0
    sigma_sm = sigma / (2 * np.sqrt(np.pi) * SMOOTH)      # noise of the smoothed image
    seg = detect_sources(sm, DET_NSIGMA * sigma_sm, npixels=DET_NPIX)
    H, W = vis.shape
    yy, xx = np.indices(vis.shape)
    if seg is None:
        labels = mask_c.astype(np.int32)
    else:
        try:
            seg = deblend_sources(sm, seg, npixels=DET_NPIX, nlevels=DEBLEND_NLEVELS,
                                  contrast=DEBLEND_CONTRAST, progress_bar=False)
        except Exception:
            pass                                    # keep the undeblended segmentation
        markers = seg.data.astype(np.int32)
        # A saturated star holds so much flux that a galaxy in the same segment
        # falls below the deblending contrast: split such segments again much
        # more finely (halo and spike pieces are merged back later).
        huge = vis >= SAT_DEBLEND_SNR * sigma
        if sat is not None:
            huge |= sat
        if huge.any():
            for L in np.unique(markers[huge & (markers > 0)]):
                one = markers == L
                try:
                    sub = deblend_sources(sm, SegmentationImage(one.astype(np.int32)), npixels=DET_NPIX,
                                          nlevels=DEBLEND_NLEVELS, contrast=SAT_DEBLEND_CONTRAST,
                                          progress_bar=False)
                except Exception:
                    continue
                if sub.nlabels > 1:
                    markers[one] = np.where(sub.data[one] > 0, sub.data[one] + markers.max(), L)
        # The central segment is split again more finely too: a small or faint
        # neighbour holding less than DEBLEND_CONTRAST of the segment's flux is
        # not split off by the deblending. Arm pieces and knots this makes are
        # merged back below (shallow saddle, or a clump inside r80).
        L = markers[H // 2, W // 2]
        if L > 0:
            one = markers == L
            try:
                sub = deblend_sources(sm, SegmentationImage(one.astype(np.int32)), npixels=DET_NPIX,
                                      nlevels=DEBLEND_NLEVELS, contrast=TARGET_DEBLEND_CONTRAST,
                                      progress_bar=False)
                if sub.nlabels > 1:
                    markers[one] = np.where(sub.data[one] > 0, sub.data[one] + markers.max(), L)
            except Exception:
                pass
        labels = watershed(-sm, markers=markers, mask=mask_c).astype(np.int32)
    # Target: label at the centre, else the most common label in the central 5x5 box.
    cy0, cx0 = H // 2, W // 2
    t = labels[cy0, cx0]
    if t == 0:
        box = labels[max(cy0 - 2, 0):cy0 + 3, max(cx0 - 2, 0):cx0 + 3]
        vals, cnt = np.unique(box[box > 0], return_counts=True)
        if len(vals):
            t = vals[np.argmax(cnt)]
        else:
            lab_ids = np.unique(labels[labels > 0])
            if not len(lab_ids):
                return labels, {}, 0
            d = [np.hypot(*(np.array(ndimage.center_of_mass(labels == k)) - (cy0, cx0))) for k in lab_ids]
            t = lab_ids[int(np.argmin(d))]
    # Trails (satellites, cosmic rays): very thin and long components are
    # artefacts; their pixels leave the mask before anything is merged, and
    # again after the edge fragments are merged (deblending can cut a trail
    # into pieces too short to be recognised on their own).
    n_trail = _remove_trails(vis, labels, t, yy, xx)
    labels = _merge_low_contrast(sm, labels, int(t), sigma, sat)

    comps = {}
    for k in np.unique(labels[labels > 0]):
        sel = labels == k
        F, cy, cx, q, pa = _moments(vis, sel, yy, xx)
        if F <= 0:
            continue
        r = _ell_radius(yy, xx, cy, cx, q, pa)
        r50, r80 = _growth_radii(vis, sel, r)
        pk = np.unravel_index(np.argmax(np.where(sel, sm, -np.inf)), vis.shape)
        comps[int(k)] = dict(F=F, cy=cy, cx=cx, q=q, pa=pa, r50=r50, r80=r80, npix=int(sel.sum()),
                             py=int(pk[0]), px=int(pk[1]), peak=float(vis[pk]),
                             snr=float(vis[sel].sum() / (sigma * np.sqrt(sel.sum()))))
    # Edge-noise fragments: merge into the neighbour with the longest shared border.
    for k in sorted(comps, key=lambda k: comps[k]['npix']):
        c = comps[k]
        if k == t or (c['npix'] >= FRAG_MIN_NPIX and c['snr'] >= FRAG_MIN_SNR):
            continue
        sel = labels == k
        ring = ndimage.binary_dilation(sel) & ~sel
        nb = labels[ring]
        nb = nb[(nb > 0) & (nb != k)]
        if not len(nb):
            continue
        vals, cnt = np.unique(nb, return_counts=True)
        labels[sel] = vals[np.argmax(cnt)]
        del comps[k]
    if int(t) not in comps:
        return labels, comps, 0
    t = int(t)
    n2 = _remove_trails(vis, labels, t, yy, xx)
    for k in [k for k in comps if k != t and not (labels == k).any()]:
        del comps[k]
    if trails is not None:
        trails.append(n_trail + n2)

    # Clumps: small components inside the target's r80 ellipse become part of the target.
    T = comps[t]
    for k in [k for k in comps if k != t]:
        c = comps[k]
        rr = _ell_radius(np.array(c['cy']), np.array(c['cx']), T['cy'], T['cx'], T['q'], T['pa'])
        if rr <= T['r80'] and c['F'] < CLUMP_FLUX_FRAC * T['F']:
            labels[labels == k] = t
            del comps[k]
    # Re-measure the components, which may have absorbed fragments or clumps.
    for k in comps:
        sel = labels == k
        F, cy, cx, q, pa = _moments(vis, sel, yy, xx)
        r = _ell_radius(yy, xx, cy, cx, q, pa)
        r50, r80 = _growth_radii(vis, sel, r)
        comps[k].update(F=F, cy=cy, cx=cx, q=q, pa=pa, r50=r50, r80=r80, npix=int(sel.sum()))
    return labels, comps, t


# --------------------------------------------------------------------------
# Star test
# --------------------------------------------------------------------------
def star_test(imgs, labels, k, t, comp, sigma, psf, psf_fwhm, vis_i, red_i):
    """Star measurements of companion k. ``psf`` (n_bands, 25, 25), ``psf_fwhm`` (n_bands,)."""
    cy, cx = comp['py'], comp['px']
    out = dict(size_ratio=np.nan, psf_likeness=np.nan, core_conc=np.nan, core_rel=np.nan, spike_power=np.nan,
               ring_index=np.nan, n_flat=np.nan, colour=np.nan, model=None)
    # Fit on the companion's own pixels and the target's pixels around it (the
    # plane absorbs the target's light under the star). Pixels outside the
    # mask are censored (below 1 sigma) and other companions are left out.
    valid_map = stamp(((labels == k) | (labels == t)).astype(float), cy, cx, fill=0) > 0
    res = {}
    for b in (vis_i, red_i):
        d = stamp(imgs[b], cy, cx)
        valid = valid_map & np.isfinite(d)
        d = np.where(np.isfinite(d), d, 0.0)
        w = np.where(valid, 1.0 / (sigma ** 2 + (0.02 * np.abs(d)) ** 2), 0.0)
        cp, dofp, pp, cfp = fit_point_extended(d, w, psf[b], extended=False)
        ce, dofe, pe, cfe = fit_point_extended(d, w, psf[b], extended=True)
        res[b] = (cp, dofp, pp, cfp, ce, dofe, pe, cfe)
    cp, dofp, pp, cfp, ce, dofe, pe, cfe = res[vis_i]
    if np.isfinite(cp) and np.isfinite(ce):
        s = pe[2]
        out['size_ratio'] = float(np.sqrt(1 + (2.3548 * s / psf_fwhm[vis_i]) ** 2))
        out['psf_likeness'] = float(np.log10(max(cp / dofp, 1e-12) / max(ce / dofe, 1e-12)))
        out['psf_likeness'] = max(out['psf_likeness'], 0.0)
        out['model'] = (cfp[0], pp[0], pp[1])          # flux, dy, dx of the point-source fit
    snr = comp['peak'] / sigma
    out['snr'] = float(snr)
    ft = float(np.clip(imgs[vis_i][labels == t], 0, None).sum())
    out['flux_ratio'] = comp['F'] / ft if ft > 0 else np.nan
    if snr >= RING_MIN_SNR and np.isfinite(res[red_i][4]) and np.isfinite(ce):
        w_vis = np.sqrt(psf_fwhm[vis_i] ** 2 + (2.3548 * pe[2]) ** 2)
        w_red = np.sqrt(psf_fwhm[red_i] ** 2 + (2.3548 * res[red_i][6][2]) ** 2)
        den = psf_fwhm[red_i] / psf_fwhm[vis_i] - 1
        if abs(den) > 0.05:
            out['ring_index'] = float((w_red / w_vis - 1) / den)
    vis = imgs[vis_i]
    own = labels == k
    yy, xx = np.indices(vis.shape)
    r = np.hypot(yy - cy, xx - cx)
    core = vis[(r <= 1.5) & own].sum()
    ap = vis[(r <= 5) & own].sum()
    out['core_conc'] = float(core / ap) if ap > 0 else np.nan
    # The same ratio for the PSF itself: a point source must match it.
    rp = np.hypot(*(np.indices(psf[vis_i].shape) - PSF_HALF))
    psf_cc = psf[vis_i][rp <= 1.5].sum() / max(psf[vis_i][rp <= 5].sum(), 1e-12)
    out['core_rel'] = out['core_conc'] / psf_cc if np.isfinite(out['core_conc']) else np.nan
    pk = vis[cy, cx]
    # Flat-core size. On faint companions a 2 % "flat top" is just noise, so it
    # is only counted when the peak is bright enough to saturate.
    if snr < SAT_MIN_SNR:
        out['n_flat'] = 0.0
    else:
        out['n_flat'] = float(np.count_nonzero(own & (r <= 6) & (vis >= 0.98 * pk))) if pk > 0 else np.nan
    W = psf_fwhm[vis_i]
    out['spike_power'] = spike_power(vis, labels > 0, cy, cx, 3 * W, 10 * W)
    ap2 = (r <= 2 * W) & own
    fv, fr = imgs[vis_i][ap2].clip(0).sum(), imgs[red_i][ap2].clip(0).sum()
    out['colour'] = float(np.log10(fr / fv)) if fv > 0 and fr > 0 else np.nan
    return out


def is_star_like(st):
    """Provisional per-companion star decision (used to pick the pair companion
    and to subtract stars before the interaction measurements).

    A flat (saturated) core, counted only when the companion can saturate
    (peak >= SAT_FLAT_SNR or blanked pixels in it), of >= STAR_NFLAT_MIN pixels (>= STAR_NFLAT_BRIGHT
    if the companion is >= STAR_BRIGHT_RATIO x brighter than the target); or a
    bright point source (>= STAR_BRIGHT_RATIO x the target's flux, peak >=
    SAT_MIN_SNR sigma, size_ratio < STAR_BRIGHT_SIZE, core_conc >=
    STAR_BRIGHT_CORE; its ring index is not used, since a bright star's wide
    NIR wings push it far above a faint star's); or point-like in VIS *and* a
    measured colour-ring index close to that of a star (between STAR_RING_MIN
    and STAR_RING_MAX) *and* a core concentration matching the PSF.
    Faint point-like companions whose ring index cannot be measured are not
    called stars: they cannot be told apart from unresolved star-forming knots."""
    bright = np.isfinite(st.get('flux_ratio', np.nan)) and st['flux_ratio'] >= STAR_BRIGHT_RATIO
    # A flat core means saturation only when the source is bright enough to
    # saturate (or its core was blanked as saturated): the broad cores of
    # galaxies also have a few pixels within 2% of their peak.
    saturated = st.get('snr', 0) >= SAT_FLAT_SNR or st.get('n_sat_px', 0) > 0
    if saturated and np.isfinite(st['n_flat']) and st['n_flat'] >= (STAR_NFLAT_BRIGHT if bright else STAR_NFLAT_MIN):
        return True
    if (bright and st.get('snr', 0) >= SAT_MIN_SNR and np.isfinite(st['size_ratio'])
            and st['size_ratio'] < STAR_BRIGHT_SIZE and np.isfinite(st['core_conc'])
            and st['core_conc'] >= STAR_BRIGHT_CORE):
        return True
    return (np.isfinite(st['size_ratio']) and st['size_ratio'] < STAR_SIZE_MAX
            and np.isfinite(st['ring_index']) and STAR_RING_MIN < st['ring_index'] < STAR_RING_MAX
            and np.isfinite(st.get('core_rel', np.nan)) and st['core_rel'] >= STAR_CORE_MIN)


# --------------------------------------------------------------------------
# Asymmetry family
# --------------------------------------------------------------------------
class Rotator:
    """180-degree rotation about a centre on the half-pixel grid: the partner
    of pixel (y, x) is (2cy - y, 2cx - x)."""

    def __init__(self, shape):
        self.shape = shape
        self.yy, self.xx = np.indices(shape)

    def partner(self, c2y, c2x):
        H, W = self.shape
        ry, rx = c2y - self.yy, c2x - self.xx
        inside = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
        return np.clip(ry, 0, H - 1), np.clip(rx, 0, W - 1), inside


def asymmetry(img, labels, own, sigma, rot, c2y0, c2x0, r_ell=None, r50=None):
    """Rotational, outer and shape asymmetry of component ``own``.

    A pixel is used only if it and its partner are both inside the image and
    both belong to ``own`` or to the empty background (label 0), and at least
    one belongs to ``own``: other components are excluded symmetrically.
    A partner outside the 1-sigma mask was set to 0 in the cutout although
    its true value can be anything up to 1 sigma; it is taken as
    min(sigma, own value), the value least in favour of asymmetry, so the
    ragged mask edge of a faint or small galaxy does not count as asymmetry.
    Both the light and the shape asymmetry are measured about the nucleus
    (see nucleus_centre), not about the centre that minimises A: a lopsided
    disc around an off-centre bulge is a disturbance, and a minimising
    centre would move towards the excess light and hide it. Returns a dict
    including the residual R = I - I_rot (0 where unused) and the centre.
    """
    in_mask = labels > 0
    ok_lab = (labels == own) | (labels == 0)
    best = None
    c2y0, c2x0 = nucleus_centre(img, labels, own, c2y0, c2x0, r50)
    # Rotation maps pixels onto pixels only about whole or half pixels; the
    # rest of the offset (up to 0.25 px) is removed by shifting the image, or
    # a sharp nucleus leaves a false +/- pair at the centre.
    sub = subpixel_offset(img, labels == own, c2y0, c2x0, r50)
    if sub != (0.0, 0.0):
        img = np.where(in_mask, ndimage.shift(img, (-sub[0], -sub[1]), order=3, mode='nearest'), img)
    for c2y in (c2y0,):
        for c2x in (c2x0,):
            ry, rx, inside = rot.partner(c2y, c2x)
            valid = inside & ok_lab & ok_lab[ry, rx] & ((labels == own) | (labels[ry, rx] == own))
            if valid.sum() < 10:
                continue
            den = np.abs(img[valid]).sum()
            Ip, Iq = _pair_values(img, in_mask, valid, ry, rx, sigma)
            n_noise = np.count_nonzero(in_mask[valid] & in_mask[ry, rx][valid])
            A = (np.abs(Ip - Iq).sum() - n_noise * 2 * sigma / np.sqrt(np.pi)) / den if den > 0 else np.nan
            if best is None or (np.isfinite(A) and A < best[0]):
                best = (A, c2y, c2x, valid, ry, rx)
    if best is None:
        return None
    A, c2y, c2x, valid, ry, rx = best
    own_m = labels == own
    excl = 1.0 - np.count_nonzero(valid & own_m) / max(np.count_nonzero(own_m), 1)
    out = dict(A=max(float(A), 0.0), cy=c2y / 2.0, cx=c2x / 2.0, excl=float(excl), valid=valid, ry=ry, rx=rx)
    # Shape asymmetry on the outline of the component's light, smoothed, so the
    # one-pixel tendrils that noise grows on the 1-sigma mask edge do not count
    # (structures >= 2 px wide, about the VIS FWHM, at >= 1 sigma survive).
    B = ndimage.gaussian_filter(np.where(own_m, img, 0.0), SHAPE_SMOOTH) > SHAPE_LEVEL * sigma
    out['A_shape'] = shape_asymmetry(B, labels, own, centre=(c2y, c2x))
    out['B'] = B
    if r_ell is not None:
        outer = valid & (r_ell > r50)
        den = np.abs(img[outer]).sum()
        Ip, Iq = _pair_values(img, in_mask, outer, ry, rx, sigma)
        n_noise = np.count_nonzero(in_mask[outer] & in_mask[ry, rx][outer])
        out['A_outer'] = max(float((np.abs(Ip - Iq).sum() - n_noise * 2 * sigma / np.sqrt(np.pi)) / den), 0.0) \
            if den > 0 else np.nan
    R = np.zeros_like(img)
    Ip, Iq = _pair_values(img, in_mask, valid, ry, rx, sigma)
    R[valid] = Ip - Iq
    out['R'] = R
    return out


def nucleus_centre(img, labels, own, c2y0, c2x0, r50=None):
    """The nucleus of component ``own``, in half-pixel units (2y, 2x).

    The brightest point of its light smoothed by NUCLEUS_SMOOTH px, searched
    within max(r50, 3) px of the starting centre (c2y0/2, c2x0/2) so a bright
    clump far out in the disc is not taken; then the flux-weighted centroid
    of the pixels connected to it above 90 % of its value, so a flat
    (saturated, filled) core is centred on its middle and noise does not
    move the centre by a whole pixel. Rounded to the nearest half pixel."""
    own_m = labels == own
    sm = ndimage.gaussian_filter(np.where(own_m, np.clip(img, 0, None), 0.0), NUCLEUS_SMOOTH)
    yy, xx = np.indices(img.shape)
    rw = max(r50 if r50 is not None and np.isfinite(r50) else 0.0, 3.0)
    win = own_m & (np.hypot(yy - c2y0 / 2.0, xx - c2x0 / 2.0) <= rw)
    if not win.any():
        return c2y0, c2x0
    k = np.argmax(np.where(win, sm, -np.inf))
    py, px = np.unravel_index(k, img.shape)
    lab, _ = ndimage.label(own_m & (sm >= 0.9 * sm[py, px]))
    core = lab == lab[py, px]
    w = sm[core]
    if not w.sum() > 0:                         # no positive light around the peak
        return c2y0, c2x0
    cy, cx = (w * yy[core]).sum() / w.sum(), (w * xx[core]).sum() / w.sum()
    c2y, c2x = int(round(2 * cy)), int(round(2 * cx))
    # Refine within +/- 1 px to where the bulge itself (light within
    # NUCLEUS_CORE px) is most symmetric: half a pixel off the nucleus leaves
    # a strong +/- pair at the centre that is not a disturbance, while a
    # lopsided disc further out cannot pull this centre.
    I = np.where(own_m, img, 0.0)
    rc = max(NUCLEUS_CORE, 0.25 * (r50 if r50 is not None and np.isfinite(r50) else 0.0))
    H, W = img.shape
    best = (np.inf, c2y, c2x)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ay, ax = c2y + dy, c2x + dx
            sel = own_m & (np.hypot(yy - ay / 2.0, xx - ax / 2.0) <= rc)
            ry, rx = ay - yy[sel], ax - xx[sel]
            ins = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
            if ins.sum() < 5:
                continue
            a = np.abs(I[sel][ins] - I[ry[ins], rx[ins]]).sum() / max(np.abs(I[sel][ins]).sum(), 1e-12)
            if a < best[0]:
                best = (a, ay, ax)
    return best[1], best[2]


def subpixel_offset(img, own_m, c2y, c2x, r50=None):
    """Offset (dy, dx), within +/- 0.25 px, from the half-pixel point
    (c2y/2, c2x/2) to the point about which the bulge (the target's light
    within NUCLEUS_CORE px, or r50/4) is most symmetric, found by shifting a
    stamp with cubic interpolation in SUBPIXEL_STEP steps."""
    rc = max(NUCLEUS_CORE, 0.25 * (r50 if r50 is not None and np.isfinite(r50) else 0.0))
    h = int(np.ceil(rc)) + 2
    cy, cx = c2y / 2.0, c2x / 2.0
    # Stamp symmetric about the centre point: flipping it is the rotation.
    ys = np.arange(int(np.floor(cy - h)), int(np.ceil(cy + h)) + 1)
    xs = np.arange(int(np.floor(cx - h)), int(np.ceil(cx + h)) + 1)
    ys = ys[np.abs(ys - cy) <= h + 0.5]; xs = xs[np.abs(xs - cx) <= h + 0.5]
    if (ys.min() < 0 or xs.min() < 0 or ys.max() >= img.shape[0] or xs.max() >= img.shape[1]
            or not np.isclose(ys.mean(), cy) or not np.isclose(xs.mean(), cx)):
        return 0.0, 0.0
    st = np.where(own_m[np.ix_(ys, xs)], img[np.ix_(ys, xs)], 0.0)
    yy, xx = np.meshgrid(ys - cy, xs - cx, indexing='ij')
    core = np.hypot(yy, xx) <= rc
    best = (np.inf, 0.0, 0.0)
    for dy in np.arange(-0.25, 0.25 + 1e-9, SUBPIXEL_STEP):
        for dx in np.arange(-0.25, 0.25 + 1e-9, SUBPIXEL_STEP):
            s_ = ndimage.shift(st, (-dy, -dx), order=3, mode='nearest')
            a = np.abs(s_ - s_[::-1, ::-1])[core].sum()
            if a < best[0]:
                best = (a, float(dy), float(dx))
    return best[1], best[2]


def shape_asymmetry(B, labels, own, return_centre=False, centre=None):
    """Shape asymmetry of the outline B (bool image).

    With ``centre`` (half-pixel units, as from nucleus_centre) it is measured
    about that point only; this is what asymmetry() does. Without it the
    centre is searched on a half-pixel grid within +/- SHAPE_CENTRE_SEARCH
    half-pixels of the outline's centroid, keeping the smallest value (the
    outline's most symmetric view, kept for comparison). Pixels of other
    components (and their partners) are left out, as for the light
    asymmetry. Works on a crop around the outline."""
    if not B.any():
        return (np.nan, np.nan, np.nan) if return_centre else np.nan
    H, W = B.shape
    Y, X = np.nonzero(B)
    c2y0, c2x0 = (int(round(2 * Y.mean())), int(round(2 * X.mean()))) if centre is None else centre
    m = SHAPE_CENTRE_SEARCH // 2 + 2
    hy = int(np.abs(Y - c2y0 / 2).max()) + m
    hx = int(np.abs(X - c2x0 / 2).max()) + m
    y0, y1 = c2y0 // 2 - hy, c2y0 // 2 + hy + 1
    x0, x1 = c2x0 // 2 - hx, c2x0 // 2 + hx + 1
    # Crop (outside the image: label -1, invalid).
    Bc = np.zeros((y1 - y0, x1 - x0), bool)
    Lc = np.full((y1 - y0, x1 - x0), -1, np.int64)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    Bc[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = B[sy0:sy1, sx0:sx1]
    Lc[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = labels[sy0:sy1, sx0:sx1]
    ok = (Lc == own) | (Lc == 0)
    is_own = Lc == own
    yy, xx = np.indices(Bc.shape)
    def at(c2y, c2x):
        ry, rx = c2y - 2 * y0 - yy, c2x - 2 * x0 - xx
        inside = (ry >= 0) & (ry < Bc.shape[0]) & (rx >= 0) & (rx < Bc.shape[1])
        ryc, rxc = np.clip(ry, 0, Bc.shape[0] - 1), np.clip(rx, 0, Bc.shape[1] - 1)
        v = inside & ok & ok[ryc, rxc] & (is_own | is_own[ryc, rxc])
        nb = np.count_nonzero(Bc & v)
        return np.count_nonzero((Bc != Bc[ryc, rxc]) & v) / (2 * nb) if nb >= 10 else np.inf
    if centre is not None:
        a = at(c2y0, c2x0)
        a = float(a) if np.isfinite(a) else np.nan
        return (a, c2y0 / 2.0, c2x0 / 2.0) if return_centre else a
    # Coarse grid (whole pixels), then the half-pixel neighbours of the best.
    S_ = SHAPE_CENTRE_SEARCH
    best = min((at(c2y, c2x), c2y, c2x) for c2y in range(c2y0 - S_, c2y0 + S_ + 1, 2)
               for c2x in range(c2x0 - S_, c2x0 + S_ + 1, 2))
    _, by, bx = best
    best = min([best] + [(at(by + dy, bx + dx), by + dy, bx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                         if dy or dx])
    a = float(best[0]) if np.isfinite(best[0]) else np.nan
    return (a, best[1] / 2.0, best[2] / 2.0) if return_centre else a


def _pair_values(img, in_mask, sel, ry, rx, sigma):
    """Values of the pixels in ``sel`` and of their partners, a pixel outside
    the mask taking min(sigma, partner's value) instead of 0 (see asymmetry)."""
    Ip, Iq = img[sel], img[ry, rx][sel]
    out_p, out_q = ~in_mask[sel], ~in_mask[ry, rx][sel]
    return (np.where(out_p, np.minimum(sigma, Iq), Ip), np.where(out_q, np.minimum(sigma, Ip), Iq))


def tidal_structures(asym, r_ell, r_min, r50, sigma, F_target, A_target_px):
    """Largest coherent positive structure in the non-symmetric residual
    outside the r_min ellipse (r80: the disc body, where real spiral arms are
    never perfectly symmetric, is left out; bars and two-armed spirals cancel
    in I - I_rot anyway)."""
    R = np.where(asym['valid'] & (r_ell > r_min), asym['R'], 0.0)
    Rs = ndimage.gaussian_filter(R, TIDAL_SMOOTH, mode='constant')
    # Noise of R is sqrt(2) sigma per pixel; a Gaussian of width s averages it
    # down by 1 / (2 sqrt(pi) s).
    thr = TIDAL_NSIGMA * np.sqrt(2) * sigma / (2 * np.sqrt(np.pi) * TIDAL_SMOOTH)
    det = (Rs > thr) & asym['valid']
    lab, n = ndimage.label(det)
    zero = dict(area=0.0, flux=0.0, elong=0.0, length=0.0, reach=0.0)
    if n == 0:
        return zero
    areas = ndimage.sum(det, lab, np.arange(1, n + 1))
    fluxes = ndimage.sum(np.clip(R, 0, None), lab, np.arange(1, n + 1))
    keep = np.flatnonzero(areas >= max(TIDAL_MIN_AREA, TIDAL_MIN_FRAC * A_target_px))
    if not len(keep):
        return zero
    j = keep[np.argmax(fluxes[keep])]
    sel = lab == j + 1
    yy, xx = np.nonzero(sel)
    cov = np.cov(np.stack([yy, xx])) if len(yy) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))
    elong = 1 - np.sqrt(max(ev[0], 1e-6) / max(ev[1], 1e-6))
    length = 4 * np.sqrt(max(ev[1], 0))          # ~ full extent along the major axis
    # Reach: how far beyond the r_min (r80) ellipse the structure extends, in
    # units of r_min. A lopsided disc leaves a crescent hugging the edge
    # (small reach); a tail or plume extends outwards.
    reach = float(r_ell[sel].max() / max(r_min, 1.0) - 1.0)
    return dict(area=float(areas[j] / max(A_target_px, 1)), flux=float(fluxes[j] / max(F_target, 1e-12)),
                elong=float(elong), length=float(length / max(r50, 0.5)), reach=reach)


def noise_twin(work, labels, t, at, sigma, rot, r_ell, T, seed):
    """Disturbance measurements of the target's symmetric noise twin.

    The twin is the target made exactly 180-degree symmetric about the
    asymmetry centre (pixel pairs inside the mask averaged; a pixel whose
    partner was masked gives its value to both), smoothed by 1 px, given new
    noise of sigma and cut like the cutouts: pixels above 1 sigma connected to
    the target. Other components keep their place, so they are excluded as in
    the real image. Measured the same way, the twin gives what noise and the
    ragged 1-sigma edge alone produce at this galaxy's size, brightness and
    shape; the real values minus the twin's are the excess (x_ features).
    Returns the mean of TWIN_N twins and their standard deviation (for a
    small galaxy of few pixels the noise alone changes the outline a lot, so
    an excess must also be large compared with this spread)."""
    own = labels == t
    other = (labels != t) & (labels > 0)
    c2y, c2x = int(round(2 * at['cy'])), int(round(2 * at['cx']))
    ry, rx, inside = rot.partner(c2y, c2x)
    I = np.where(own, work, 0.0)
    pair_in = inside & own[ry, rx]
    v = np.where(pair_in, 0.5 * (I + I[ry, rx]), I)         # symmetric value of each target pixel
    S = np.zeros_like(I)
    S[own] = v[own]
    put = own & inside & ~own[ry, rx] & ~other[ry, rx]       # mirror pixels outside the target
    S[ry[put], rx[put]] = v[put]
    sup = S != 0
    w = ndimage.gaussian_filter(sup.astype(float), 1.0)
    Ss = np.where(sup, ndimage.gaussian_filter(S, 1.0) / np.maximum(w, 1e-6), 0.0)
    rng = np.random.default_rng(seed)
    cy = min(max(int(round(T['cy'])), 0), I.shape[0] - 1)
    cx = min(max(int(round(T['cx'])), 0), I.shape[1] - 1)
    res = []
    for _ in range(TWIN_N):
        M = Ss + sigma * rng.standard_normal(S.shape)
        m = (M > sigma) & ~other
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        if n == 0:
            continue
        k = lab[cy, cx]
        if k == 0:
            k = 1 + int(np.argmax(ndimage.sum(m, lab, np.arange(1, n + 1))))
        m = clean_mask(lab == k)
        mlab = np.where(other, labels, np.where(m, t, 0)).astype(np.int32)
        img = np.where(m, M, 0.0)
        img[other] = work[other]
        a = asymmetry(img, mlab, t, sigma, rot, c2y, c2x, r_ell=r_ell, r50=T['r50'])
        if a is None:
            continue
        td = tidal_structures(a, r_ell, T['r80'], T['r50'], sigma, T['F'], T['npix'])
        res.append([a['A'], a['A_outer'], a['A_shape'], td['area'], td['flux']])
    if not res:
        return np.full(5, np.nan), np.full(5, np.nan)
    res = np.array(res)
    return np.nanmean(res, axis=0), (np.nanstd(res, axis=0, ddof=1) if len(res) > 1 else np.full(5, np.nan))


def symmetric_fill(img, labels, own, asym):
    """Copy of img where pixels of other components are replaced by their
    180-degree partner (if that belongs to ``own``/background), so masking a
    companion does not itself create a one-sided (m = 1) signal."""
    J = img.copy()
    other = (labels != own) & (labels != 0)
    ry, rx = asym['ry'], asym['rx']
    good_p = ((labels[ry, rx] == own) | (labels[ry, rx] == 0))
    fill = other & good_p
    J[fill] = img[ry, rx][fill]
    J[other & ~good_p] = 0.0
    return J


def fourier_shift(J, cy, cx, r_ell, r50, r80):
    """m = 1 and m = 2 amplitudes/phases in the r50-r80 annulus, and the shift
    of the outer-light centre relative to the inner-light centre."""
    yy, xx = np.indices(J.shape)
    ann = (r_ell > r50) & (r_ell <= r80)
    v = np.clip(J[ann], 0, None)
    S = v.sum()
    if S <= 0:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(2)
    th = np.arctan2(yy[ann] - cy, xx[ann] - cx)
    z1 = (v * np.exp(1j * th)).sum() / S
    z2 = (v * np.exp(2j * th)).sum() / S
    inner, outer = r_ell <= r50, r_ell > r50
    vi, vo = np.clip(J[inner], 0, None), np.clip(J[outer], 0, None)
    if vi.sum() > 0 and vo.sum() > 0:
        ci = np.array([(vi * yy[inner]).sum(), (vi * xx[inner]).sum()]) / vi.sum()
        co = np.array([(vo * yy[outer]).sum(), (vo * xx[outer]).sum()]) / vo.sum()
        shift = (co - ci) / max(r50, 0.5)
    else:
        shift = np.zeros(2)
    return abs(z1), np.angle(z1), abs(z2), np.angle(z2) / 2, shift


def bridge_ratio(img, labels, T, C, t, k, sigma):
    """Light along the line between two galaxies compared with the sum of
    their mirrored profiles (each galaxy's light on its far side, reflected).
    > 1 means extra light between them (a bridge or tidal stretching)."""
    p0, p1 = np.array([T['cy'], T['cx']]), np.array([C['cy'], C['cx']])
    d = np.hypot(*(p1 - p0))
    if d < 2:
        return np.nan
    u = (p1 - p0) / d
    nrm = np.array([-u[1], u[0]])
    s_lo, s_hi = T['r50'], d - C['r50']
    if s_hi - s_lo < 2:
        s_lo, s_hi = 0.4 * d, 0.6 * d
    s = np.arange(s_lo, s_hi + 1e-9, 0.5)
    obs, mod = [], []
    for off in (-1, 0, 1):
        pts = p0[:, None] + u[:, None] * s + nrm[:, None] * off
        mt = 2 * p0[:, None] - pts                 # target's mirror points (far side of T)
        mc = 2 * p1[:, None] - pts                 # companion's mirror points (far side of C)
        H, W = img.shape
        inside = lambda q: (q[0] >= 0) & (q[0] <= H - 1) & (q[1] >= 0) & (q[1] <= W - 1)
        ok = inside(pts) & inside(mt) & inside(mc)
        lt = labels[np.clip(np.round(mt[0]).astype(int), 0, H - 1), np.clip(np.round(mt[1]).astype(int), 0, W - 1)]
        lc = labels[np.clip(np.round(mc[0]).astype(int), 0, H - 1), np.clip(np.round(mc[1]).astype(int), 0, W - 1)]
        ok &= ((lt == t) | (lt == 0)) & ((lc == k) | (lc == 0))
        if not ok.any():
            continue
        o = ndimage.map_coordinates(img, pts[:, ok], order=1)
        m = ndimage.map_coordinates(img, mt[:, ok], order=1) + ndimage.map_coordinates(img, mc[:, ok], order=1)
        obs.append(o)
        mod.append(m)
    if not obs:
        return np.nan
    o, m = np.concatenate(obs), np.concatenate(mod)
    return float(o.sum() / np.maximum(m, sigma).sum())


# --------------------------------------------------------------------------
# One galaxy
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Bright stars: saturated cores, halo fragments, halo and spikes
# --------------------------------------------------------------------------
def fill_saturated(imgs, vis_i, mask_c, sigma):
    """Fill saturated star cores in place. In the cutouts they are blanked to 0
    inside the mask; a hole whose 2-px rim has a median above SAT_RING_NSIGMA
    sigma is one (noise gaps inside a galaxy have rims near 1 sigma). Every
    band's blanked pixels there get that band's rim maximum: a flat top.
    Returns a map of the filled pixels."""
    vis = imgs[vis_i]
    filled = np.zeros(vis.shape, bool)
    hole = mask_c & (vis <= 0)
    lab, n = ndimage.label(hole, structure=np.ones((3, 3)))
    if n == 0:
        return filled
    H, W = vis.shape
    for j, sl in enumerate(ndimage.find_objects(lab), start=1):
        y0, y1 = max(sl[0].start - 3, 0), min(sl[0].stop + 3, H)
        x0, x1 = max(sl[1].start - 3, 0), min(sl[1].stop + 3, W)
        h = lab[y0:y1, x0:x1] == j
        ring = ndimage.binary_dilation(h, iterations=2) & ~h & (vis[y0:y1, x0:x1] > 0)
        if ring.sum() < 4 or np.median(vis[y0:y1, x0:x1][ring]) < SAT_RING_NSIGMA * sigma:
            continue
        for b in range(imgs.shape[0]):
            sub = imgs[b, y0:y1, x0:x1]
            rv = sub[ring]
            sub[h & (sub <= 0)] = rv.max() if rv.size else 0.0
        filled[y0:y1, x0:x1] |= h
    return filled


def _remeasure(vis, labels, comps, yy, xx):
    """Update the components' moments after pixels moved between them; drop
    components left without pixels."""
    for k in list(comps):
        sel = labels == k
        if not sel.any():
            del comps[k]
            continue
        F, cy, cx, q, pa = _moments(vis, sel, yy, xx)
        if F <= 0:
            continue
        r = _ell_radius(yy, xx, cy, cx, q, pa)
        r50, r80 = _growth_radii(vis, sel, r)
        comps[k].update(F=F, cy=cy, cx=cx, q=q, pa=pa, r50=r50, r80=r80, npix=int(sel.sum()))


def _trail_shaped(sel):
    """A very thin (axis ratio < TRAIL_Q_MAX), long (>= TRAIL_MIN_LEN) set of pixels."""
    Y, X = np.nonzero(sel)
    if len(Y) < 20:
        return False
    ev = np.linalg.eigvalsh(np.cov(np.vstack([Y, X]).astype(float)))
    return bool(ev[1] > 0 and np.sqrt(max(ev[0], 0) / ev[1]) < TRAIL_Q_MAX and 4 * np.sqrt(ev[1]) >= TRAIL_MIN_LEN)


def spike_beyond_edge(labels, t, T, near):
    """Target pixels in ``near`` (around a star's spikes) beyond the galaxy's
    own edge: the SPIKE_EDGE_PCT percentile of the elliptical radius (target
    T's ellipse) of the target's outline pixels away from ``near``."""
    own = labels == t
    out = np.zeros(labels.shape, bool)
    rim = own & ~ndimage.binary_erosion(own) & ~near
    if rim.sum() < 10 or not (own & near).any():
        return out
    yy, xx = np.nonzero(rim)
    r_edge = np.percentile(_ell_radius(yy, xx, T['cy'], T['cx'], T['q'], T['pa']), SPIKE_EDGE_PCT)
    yy, xx = np.nonzero(own & near)
    m = _ell_radius(yy, xx, T['cy'], T['cx'], T['q'], T['pa']) > r_edge
    out[yy[m], xx[m]] = True
    return out


def star_side_beyond(labels, t, T, near, sy, sx):
    """Target pixels within STAR_SIDE_HALF_ANGLE of the direction from the
    target's centre to a star at (sy, sx) that lie beyond the galaxy's extent
    on its far side: the largest elliptical radius of the target's outline
    pixels (away from ``near``) within the same angle of the opposite
    direction, plus STAR_SIDE_MARGIN px."""
    own = labels == t
    out = np.zeros(labels.shape, bool)
    a_s = np.arctan2(sy - T['cy'], sx - T['cx'])
    rim = own & ~ndimage.binary_erosion(own) & ~near
    yy, xx = np.nonzero(rim)
    dang = np.angle(np.exp(1j * (np.arctan2(yy - T['cy'], xx - T['cx']) - a_s)))
    far = np.abs(dang) >= np.pi - STAR_SIDE_HALF_ANGLE
    if far.sum() < 5:
        return out
    r_far = _ell_radius(yy[far], xx[far], T['cy'], T['cx'], T['q'], T['pa']).max() + STAR_SIDE_MARGIN
    yy, xx = np.nonzero(own)
    dang = np.angle(np.exp(1j * (np.arctan2(yy - T['cy'], xx - T['cx']) - a_s)))
    m = (np.abs(dang) <= STAR_SIDE_HALF_ANGLE) & \
        (_ell_radius(yy, xx, T['cy'], T['cx'], T['q'], T['pa']) > r_far)
    out[yy[m], xx[m]] = True
    return out


def rejoin_cut_pieces(vis, labels, t, T, cut, sigma, near_spike):
    """After a star's halo or spikes (``cut``) were taken out of the target,
    the pieces of it no longer connected to its peak are either the target's
    own outskirts beyond a spike (they stay with the target: the spike band and
    its mirror image are all that is left out) or other galaxies that
    deblending had joined to it (they get a label of their own). A piece is
    another galaxy if its (smoothed) light peaks inside it, more than
    FRAG_PEAK_TOL px from the cut and by >= PIECE_PEAK_NSIGMA sigma above the
    piece's light along the cut; the target's outskirts get brighter towards
    the cut instead. A piece lying mostly (>= half) along a spike, within
    SPIKE_WING_WIDEN times its mask width (``near_spike``), is the spike's
    wing and also gets a label of its own."""
    lab, n = ndimage.label(labels == t, structure=np.ones((3, 3)))
    if n <= 1:
        return
    main = lab[int(T['py']), int(T['px'])]
    if main == 0:
        main = 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))))
    sm = ndimage.gaussian_filter(vis, 1.5)
    dist = ndimage.distance_transform_edt(~cut)
    edge = ndimage.binary_dilation(cut, iterations=2)
    nxt = labels.max() + 1
    for j in range(1, n + 1):
        if j == main:
            continue
        sel = lab == j
        ys, xs = np.nonzero(sel)
        k = int(np.argmax(sm[ys, xs]))
        rim = sel & edge
        own_peak = (dist[ys[k], xs[k]] > FRAG_PEAK_TOL and
                    (not rim.any() or sm[ys[k], xs[k]] - np.median(sm[rim]) >= PIECE_PEAK_NSIGMA * sigma))
        wing = near_spike[sel].mean() >= 0.5
        if own_peak or wing or not rim.any():
            labels[sel] = nxt
            nxt += 1


def spike_hidden(vis, labels, t, T, sigma, cy, cx, a, r_from):
    """Target pixels under the spike from the star at (cy, cx) in direction
    ``a`` (from r_from out) where the spike does not show on the target. Along
    the spike, in cross-sections SPIKE_FILL_STEP px long, the median light on
    the spike's axis (|perp| <= half the mask half-width) is compared with the
    median light of the target just beside the spike (1-4 px outside the mask,
    both sides, so a gradient across the spike cancels), both after taking out
    the target's (T's) median light at their elliptical radius: near the
    nucleus the spike's axis is closer to it than the pixels beside it, and
    so brighter even without a spike. The spike shows where this excess is
    >= SPIKE_SEEN_NSIGMA times its noise and >= SPIKE_SEEN_FRAC of the
    target's light there; elsewhere its pixels are returned."""
    H, W = labels.shape
    yy, xx = np.nonzero(labels == t)
    dy, dx = yy - cy, xx - cx
    al = dx * np.cos(a) + dy * np.sin(a)
    pp = np.abs(-dx * np.sin(a) + dy * np.cos(a))
    hw = SPIKE_HALF_WIDTH + 0.03 * al
    ok = al >= r_from
    band = ok & (pp <= hw)
    out = np.zeros(labels.shape, bool)
    if not band.any():
        return out
    core = ok & (pp <= 0.5 * hw)
    side = ok & (pp >= hw + 1) & (pp <= hw + 4)
    sec = np.floor(al / SPIKE_FILL_STEP).astype(int)
    # The target's light profile (median per elliptical-radius ring, from
    # its pixels away from this spike).
    ri = _ell_radius(yy, xx, T['cy'], T['cx'], T['q'], T['pa']).astype(int)
    off = ~(ok & (pp <= hw + 4))
    n_r = ri.max() + 1
    cnt = np.bincount(ri[off], minlength=n_r)
    prof = np.full(n_r, np.nan)
    vt = vis[yy, xx]
    for q in np.flatnonzero(cnt >= 5):
        prof[q] = np.median(vt[off & (ri == q)])
    good = np.isfinite(prof)
    prof = (np.interp(np.arange(n_r), np.flatnonzero(good), prof[good]) if good.sum() >= 2
            else np.zeros(n_r))
    lev = prof[ri]
    v = vt - lev
    for j in np.unique(sec[band]):
        inj = sec == j
        c, sd = v[inj & core], v[inj & side]
        if len(c) < 2 or len(sd) < 4:
            seen = True                      # cannot tell: treat as seen (masked as before)
        else:
            ex = np.median(c) - np.median(sd)
            noise = 1.25 * sigma * np.sqrt(1.0 / len(c) + 1.0 / len(sd))
            seen = ex >= SPIKE_SEEN_NSIGMA * noise and ex >= SPIKE_SEEN_FRAC * max(np.median(lev[inj & side]), 0.0)
        if not seen:
            m = inj & band
            out[yy[m], xx[m]] = True
    return out


def merge_star_fragments(labels, comps, t, star, yy, xx):
    """Pieces of a bright star's halo or spikes that deblending split off look
    like galaxy companions. A companion touching star ``star`` whose
    brightest (smoothed) point is within FRAG_PEAK_TOL px of its point nearest
    the star (its light rises towards the star: no peak of its own) joins the
    star. Repeated until nothing changes. Returns the merged labels."""
    S = comps[star]
    merged = []
    changed = True
    while changed:
        changed = False
        near = ndimage.binary_dilation(labels == star, iterations=2)
        for k in [k for k in comps if k not in (t, star)]:
            sel = labels == k
            if not (sel & near).any():
                continue
            c = comps[k]
            d = np.hypot(yy[sel] - S['py'], xx[sel] - S['px'])
            if np.hypot(c['py'] - S['py'], c['px'] - S['px']) <= d.min() + FRAG_PEAK_TOL:
                labels[sel] = star
                merged.append(k)
                del comps[k]
                changed = True
    return merged


def halo_radius(vis, cy, cx, sigma, r_max, pct=20, level=HALO_LEVEL, keep=None):
    """Radius (px) where the star's halo meets the noise: the 20th percentile
    of the light at that radius (pixels outside the mask count as 0) drops
    below HALO_LEVEL sigma for HALO_END_RINGS rings in a row. A low percentile follows the star, not a galaxy
    that covers only some angles. At most r_max. ``pct``/``level`` change
    the percentile and level (sigma); ``keep`` (bool image) limits the
    pixels used."""
    H, W = vis.shape
    r_max = int(max(r_max, 2))
    y0, y1, x0, x1 = max(cy - r_max, 0), min(cy + r_max + 1, H), max(cx - r_max, 0), min(cx + r_max + 1, W)
    sub = vis[y0:y1, x0:x1]
    yy, xx = np.indices(sub.shape)
    r = np.hypot(yy + y0 - cy, xx + x0 - cx).astype(int).ravel()
    v = sub.ravel()
    if keep is not None:
        kk = keep[y0:y1, x0:x1].ravel()
        r, v = r[kk], v[kk]
    o = np.argsort(r, kind='stable')
    r, v = r[o], v[o]
    edges = np.searchsorted(r, np.arange(r_max + 2))
    # The halo ends at the first of HALO_END_RINGS rings in a row below the
    # level: near a star close to the image edge, the blank border (or a
    # blanked core) can fill a small ring for a few radii while the halo goes on.
    below = []
    for k in range(1, r_max + 1):
        vals = v[edges[k]:edges[k + 1]]
        below.append(bool(vals.size) and np.percentile(vals, pct) < level * sigma)
        if len(below) >= HALO_END_RINGS and all(below[-HALO_END_RINGS:]):
            return float(k - HALO_END_RINGS + 1)
    tail = 0
    while tail < len(below) and below[-1 - tail]:
        tail += 1
    return float(r_max - tail + 1) if tail else float(r_max)


def halo_profile(vis, labels, k, cy, cx, n_r, sigma):
    """Radial light profile (per 1-px ring, radii 0..n_r-1) of the halo of
    star k at (cy, cx), from the pixels that belong to no other source (the
    star's own segment and the background), so galaxies and spikes barely
    move it. The cutouts are blank (0) below the 1-sigma mask, so a ring's
    median is only measured where at least HALO_RING_FILL of its pixels are
    inside the mask; further out (where the halo has sunk below 1 sigma but
    still lifts the light of a galaxy) the profile is a power law fitted to
    the outer HALO_FIT_RINGS measured rings. Without enough measured rings,
    the plain ring medians are used."""
    H, W = vis.shape
    yy, xx = np.indices(vis.shape)
    ri = np.hypot(yy - cy, xx - cx).astype(int)
    free = ((labels == 0) | (labels == k)) & (ri < n_r)
    r_f, v_f, in_f = ri[free], vis[free], (labels[free] == k)
    o = np.argsort(r_f, kind='stable')
    r_f, v_f, in_f = r_f[o], v_f[o], in_f[o]
    edges = np.searchsorted(r_f, np.arange(n_r + 1))
    prof = np.zeros(n_r)
    good = np.zeros(n_r, bool)
    for q in range(n_r):
        v, m = v_f[edges[q]:edges[q + 1]], in_f[edges[q]:edges[q + 1]]
        if v.size < 8:
            continue
        prof[q] = max(np.median(v), 0.0)
        good[q] = m.mean() >= HALO_RING_FILL and prof[q] > 0
    qs = np.flatnonzero(good & (np.arange(n_r) >= 3))
    if len(qs) >= 3:
        fit = qs[-HALO_FIT_RINGS:]
        slope, icpt = np.polyfit(np.log(fit), np.log(prof[fit]), 1)
        slope = min(slope, -1.0)                 # a halo fades at least as 1/r
        q_last = qs[-1]
        rr = np.arange(q_last + 1, n_r)
        prof[q_last + 1:] = np.exp(icpt) * rr.astype(float) ** slope
    return prof


def remove_halo_gradient(work, labels, t, T, sy, sx):
    """What is left of a bright star's halo across a galaxy inside it is a
    gradient towards the star; rotated by 180 degrees it leaves a dipole
    (brighter on the star side) that the radial profile cannot remove where
    the cutout is blank below 1 sigma. Fit the odd part of the target's light
    about its nucleus c (the centre the asymmetries use; the light centroid
    is pulled towards the star by the halo itself), I - I_rot =
    2 a (u . (x - c)), with u the unit vector towards the star, over the
    pixel pairs inside the target, and subtract a (u . (x - c)) when a > 0
    (star side brighter). In place."""
    own = labels == t
    ys, xs = np.nonzero(own)
    c2y, c2x = nucleus_centre(work, labels, t, int(round(2 * T['cy'])), int(round(2 * T['cx'])), r50=T['r50'])
    cy, cx = c2y / 2.0, c2x / 2.0
    d = np.hypot(sy - cy, sx - cx)
    if d <= 0 or len(ys) < 20:
        return
    uy, ux = (sy - cy) / d, (sx - cx) / d
    H, W = work.shape
    ry, rx = c2y - ys, c2x - xs
    ok = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
    ok[ok] = own[ry[ok], rx[ok]]
    if ok.sum() < 20:
        return
    p = (ys[ok] - cy) * uy + (xs[ok] - cx) * ux
    D = work[ys[ok], xs[ok]] - work[ry[ok], rx[ok]]
    a = (p * D).sum() / max(2 * (p * p).sum(), 1e-12)
    if a > 0:
        work[ys, xs] -= a * ((ys - cy) * uy + (xs - cx) * ux)


def spike_angles(vis, sigma, cy, cx, r_in, r_out, exclude=None):
    """Directions (radians) of the diffraction spikes of a bright star: angle
    bins (4 deg) between r_in and r_out whose mean log brightness exceeds that
    of their surroundings (8-32 deg away) by SPIKE_CONTRAST, in both the inner
    and the outer half of the ring (a galaxy seldom lines up radially like a
    spike over the whole ring). Pixels in ``exclude`` (other sources, such as
    the target galaxy) are left out, so a galaxy lying in the ring is not
    taken for a spike; a real spike crossing it still shows outside it."""
    H, W = vis.shape
    r_out = int(np.ceil(r_out))
    y0, y1, x0, x1 = max(cy - r_out, 0), min(cy + r_out + 1, H), max(cx - r_out, 0), min(cx + r_out + 1, W)
    sub = np.log10(1 + np.clip(vis[y0:y1, x0:x1], 0, None) / sigma)
    yy, xx = np.indices(sub.shape)
    dy, dx = yy + y0 - cy, xx + x0 - cx
    if exclude is not None:
        # r = 0 (< r_in) puts these pixels outside every ring.
        dy = np.where(exclude[y0:y1, x0:x1], 0, dy); dx = np.where(exclude[y0:y1, x0:x1], 0, dx)
    r = np.hypot(dy, dx)
    tb = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 90).astype(int) % 90
    r_mid = 0.5 * (r_in + r_out)
    hits = []
    for lo, hi in ((r_in, r_mid), (r_mid, r_out)):
        sel = (r >= lo) & (r < hi)
        cnt = np.bincount(tb[sel], minlength=90)
        if (cnt > 0).sum() < 20:              # a star in a corner still shows a quarter of its spikes
            return []
        prof = np.where(cnt > 0, np.bincount(tb[sel], sub[sel], minlength=90) / np.maximum(cnt, 1), np.nan)
        base = np.array([np.nanmedian(np.r_[prof[(b + np.arange(2, 9)) % 90], prof[(b - np.arange(2, 9)) % 90]])
                         for b in range(90)])
        hits.append(np.nan_to_num(prof - base, nan=-np.inf) > SPIKE_CONTRAST)
    good = hits[0] & hits[1]
    if not good.any():
        return []
    # One direction per run of neighbouring bins.
    lab, n = ndimage.label(np.r_[good, good[:1]])
    angles = []
    for j in range(1, n + 1):
        b = np.flatnonzero(lab[:90] == j)
        if not len(b):
            continue
        angles.append((b.mean() + 0.5) / 90 * 2 * np.pi - np.pi)
    return angles


def refine_spike_angles(vis, sigma, cy, cx, angles, r_in, exclude=None):
    """Refine spike directions (radians) to SPIKE_REFINE_STEP: spike_angles
    finds them in 4-degree bins near the star, too coarse for a spike that
    crosses the whole cutout (2 deg is 7 px at 200 px). Each is moved within
    +/- 4 deg to where the median log brightness along the ray, from r_in to
    the image edge, is highest (pixels in ``exclude`` and blank pixels left
    out)."""
    H, W = vis.shape
    lv = np.log10(1 + np.clip(vis, 0, None) / sigma)
    r = np.arange(r_in, np.hypot(H, W), 1.0)
    out = []
    for a0 in angles:
        best = (-np.inf, a0)
        for a in a0 + np.radians(np.arange(-4.0, 4.0 + 1e-9, SPIKE_REFINE_STEP)):
            y = np.round(cy + r * np.sin(a)).astype(int)
            x = np.round(cx + r * np.cos(a)).astype(int)
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            y, x = y[ok], x[ok]
            # Blank cutout pixels (outside the footprint) say nothing.
            keep = vis[y, x] != 0
            if exclude is not None:
                keep &= ~exclude[y, x]
            y, x = y[keep], x[keep]
            if y.size < 10:
                continue
            s = np.median(lv[y, x])
            if s > best[0]:
                best = (s, a)
        out.append(best[1])
    return out


def star_mask(shape, cy, cx, r_halo, angles, r_spike, widen=1.0):
    """Pixels of a star's halo (disc of radius r_halo) and of its spikes
    (rays from the star along ``angles``, from r_spike outwards; ``widen``
    times the usual width)."""
    yy, xx = np.indices(shape)
    dy, dx = yy - cy, xx - cx
    r = np.hypot(dy, dx)
    m = r <= r_halo
    for a in angles:
        along = dx * np.cos(a) + dy * np.sin(a)
        perp = np.abs(-dx * np.sin(a) + dy * np.cos(a))
        m |= (along >= r_spike) & (perp <= widen * (SPIKE_HALF_WIDTH + 0.03 * along))
    return m


def measure_galaxy(imgs, psf, psf_fwhm, vis_i, red_i, views=None):
    """Full measurement vector of one cutout.

    Returns (features (N_FEATURES,) float, meta (N_META,) float); features are
    NaN where not measurable (filled later with medians). A dict ``views`` is
    filled with the maps behind the target's asymmetries, for the montages:
    'own' (the target's pixels), 'light' (I - I_rot about the nucleus, 0 where
    unused), 'shape' (+1 outline pixel whose rotated partner is outside the
    outline, -1 the reverse, 0 symmetric or unused), 'outline', 'used' (the
    pixels the asymmetry uses) and the centre 'cy', 'cx'.
    """
    f = np.full(N_FEATURES, np.nan)
    meta = np.full(N_META, np.nan)
    imgs = np.where(np.isfinite(imgs), imgs, 0.0).astype(np.float64)
    vis = imgs[vis_i]
    mask = vis > 0
    if mask.sum() < 30:
        return None, None
    sigma = noise_sigma(vis, mask)
    mask_c = clean_mask(mask)
    sat = fill_saturated(imgs, vis_i, mask_c, sigma)      # in place: vis is imgs[vis_i]
    f[FI['n_sat_cores']] = ndimage.label(sat)[1]
    trails = []
    yy, xx = np.indices(vis.shape)
    H0, W0 = vis.shape
    # ---- trails touching or crossing sources. The image is split into
    # components with the trails painted out (each trail pixel gets the light
    # just beyond the trail on its two sides, and leaves the mask unless both
    # sides are above the 1-sigma mask level), so a galaxy is not split along
    # a trail. The measurements use the real image, with the trail's pixels
    # given a label of their own (left out symmetrically, like any
    # companion): painted light is not the galaxy's own and would add
    # asymmetry. ----
    _, n_line, geom = trail_lines(vis, mask_c, sigma)
    vis_seg = vis
    if n_line:
        vis_seg = vis.copy()
        painted, drop = paint_out_trails(vis_seg, geom, sigma)
        trail_px = painted & mask_c            # the trail's pixels in the real image's mask
        mask_c = clean_mask(mask_c & ~drop)
        trails.append(n_line)
    labels, comps, t = find_components(vis_seg, mask_c, sigma, trails, sat)
    if t == 0:
        return None, None
    # A cutout centred on a trail: no source of its own at the centre.
    if _trail_shaped(labels == t) or (n_line and np.hypot(yy[labels == t] - H0 // 2,
                                                         xx[labels == t] - W0 // 2).min() > TRAIL_CENTRE_TOL):
        return None, None
    if n_line:
        # All the trail's pixels (also those that left the mask, which still
        # hold the trail's light in the real image) are left out.
        labels[trail_px] = labels.max() + 1
        _remeasure(vis, labels, comps, yy, xx)
        if t not in comps:
            return None, None
    T = comps[t]

    # ---- is the target itself a star? Very bright, compact (half-light radius
    # within 3 PSF FWHM, which keeps out galaxies with a saturated nucleus),
    # with diffraction spikes, and either saturated at its peak or an
    # unresolved point source. Bright galaxy nuclei are blanked in the cutouts
    # too, so saturation alone does not make a star. ----
    ts = star_test(imgs, labels, t, -1, T, sigma, psf, psf_fwhm, vis_i, red_i)
    sat_peak = sat[max(T['py'] - 2, 0):T['py'] + 3, max(T['px'] - 2, 0):T['px'] + 3].any()
    Wv = psf_fwhm[vis_i]
    if ts['snr'] >= TARGET_STAR_SNR and T['r50'] <= 3 * Wv and len(spike_angles(
            vis, sigma, T['py'], T['px'], 6 * Wv, 26 * Wv)) >= 2 and (
            sat_peak or (ts['snr'] >= TARGET_STAR_SNR_UNSAT and
                         np.isfinite(ts['size_ratio']) and ts['size_ratio'] < STAR_BRIGHT_SIZE and
                         np.isfinite(ts['core_conc']) and ts['core_conc'] >= STAR_BRIGHT_CORE)):
        f[FI['f_target_star']] = 1.0
        f[FI['n_components']] = len(comps)
        return f, meta
    f[FI['f_target_star']] = 0.0
    others = sorted((k for k in comps if k != t), key=lambda k: -comps[k]['F'])

    # ---- star test of the brightest companions ----
    stars = {}
    for k in others[:MAX_STAR_TESTS]:
        stars[k] = star_test(imgs, labels, k, t, comps[k], sigma, psf, psf_fwhm, vis_i, red_i)
        stars[k]['n_sat_px'] = int((sat & (labels == k)).sum())
    star_like = [k for k in stars if is_star_like(stars[k])]

    # ---- bright stars: their halo and spike pieces are not galaxies, and the
    # target's pixels under their halo or spikes are left out (given to the
    # star, so they are excluded symmetrically like any companion). Parts of
    # the target beyond a spike stay with it (rejoin_cut_pieces). ----
    n_t0 = T['npix']
    cut = np.zeros(vis.shape, bool)     # target pixels given to stars
    fill_y, fill_x, fill_k = [], [], []  # target pixels under a spike crossing it, and the star
    near_spike = np.zeros(vis.shape, bool)
    bright = sorted((k for k in star_like if stars[k]['snr'] >= HALO_SNR), key=lambda k: -comps[k]['F'])
    for k in bright:
        if k not in comps:
            continue
        merge_star_fragments(labels, comps, t, k, yy, xx)
        S = comps[k]
        d_t = np.hypot(S['py'] - T['cy'], S['px'] - T['cx'])
        Wf = psf_fwhm[vis_i]
        r_h = halo_radius(vis, S['py'], S['px'], sigma, min(0.5 * d_t, 40 * Wf))
        # Spikes stand out beyond the halo, where the star's light no longer
        # fills every direction.
        r_in = max(r_h, 6 * Wf)
        # Other sources' bodies are left out of the spike search (a galaxy in
        # the ring is not a spike), but not their thin parts: a spike that
        # deblending merged into a galaxy's segment must still be found.
        _r = TRAIL_THIN
        _disk = np.hypot(*np.mgrid[-_r:_r + 1, -_r:_r + 1]) <= _r
        _ex = ndimage.binary_opening((labels > 0) & (labels != k), structure=_disk)
        ang = spike_angles(vis, sigma, S['py'], S['px'], r_in, r_in + 20 * Wf, exclude=_ex) \
            if stars[k]['snr'] >= SPIKE_SNR else []
        ang = refine_spike_angles(vis, sigma, S['py'], S['px'], ang, r_in, exclude=_ex)
        sm_ = star_mask(vis.shape, S['py'], S['px'], r_h, ang, r_h)
        take = sm_ & (labels > 0) & (labels != k) & ~np.isin(labels, [j for j in star_like if j != k])
        # The target keeps its own centre.
        take &= np.hypot(yy - T['cy'], xx - T['cx']) > max(T['r50'], 2.0)
        # Only where the spike stands out on the target: where the target is
        # much brighter than the spike, the spike barely changes its light and
        # its pixels stay as they are.
        for a in ang:
            take &= ~spike_hidden(vis, labels, t, T, sigma, S['py'], S['px'], a, r_h)
        # The target's pixels under a spike that shows on it are filled from
        # their mirror image (below) rather than cut out: cutting would cut a
        # band through the galaxy and leave notches in its outline. Spike
        # pieces sticking out of the galaxy have no mirror in it and are still
        # given to the star there.
        for a in ang:
            fy, fx = np.nonzero(take & (labels == t) & star_mask(vis.shape, S['py'], S['px'], -1.0, [a], r_h))
            take[fy, fx] = False
            fill_y.append(fy); fill_x.append(fx); fill_k.append(np.full(len(fy), k))
        labels[take] = k
        cut |= take
        if ang:
            ns = star_mask(vis.shape, S['py'], S['px'], -1.0, ang, r_h, widen=SPIKE_WING_WIDEN)
            near_spike |= ns
            # Spike light beyond the galaxy's own edge (a bright spike's
            # wings, wider than its mask, merged into the target) goes to the
            # star; inside the edge nothing changes.
            beyond = spike_beyond_edge(labels, t, T, ns)
            labels[beyond] = k
            cut |= beyond
        # Halo and spike light between the spikes, on the side facing the
        # star, merged into the target: beyond the galaxy's extent on its far
        # side it goes to the star.
        beyond = star_side_beyond(labels, t, T, near_spike, S['py'], S['px'])
        labels[beyond] = k
        cut |= beyond
    if bright:
        rejoin_cut_pieces(vis, labels, t, T, cut, sigma, near_spike)
        _remeasure(vis, labels, comps, yy, xx)
        if t not in comps:
            return None, None
        T = comps[t]
    f[FI['f_star_masked']] = 1.0 - T['npix'] / max(n_t0, 1)
    f[FI['star_halo_reach']] = np.nan       # no bright star
    others = sorted((k for k in comps if k != t), key=lambda k: -comps[k]['F'])
    star_like = [k for k in star_like if k in comps]
    gal_comps = [k for k in others if k not in star_like]

    # Subtract the PSF model of star-like companions from a copy of VIS used for
    # the interaction measurements (removes the star's wings from the target).
    work = vis.copy()
    for k in star_like:
        mdl = stars[k]['model']
        if mdl is None:
            continue
        flux, dy, dx = mdl
        pm = _psf_model(psf[vis_i], dy, dx, 0.0) * flux
        cy, cx = comps[k]['py'], comps[k]['px']
        y0, x0 = cy - PSF_HALF, cx - PSF_HALF
        H, W = work.shape
        ys, xs = slice(max(y0, 0), min(y0 + 2 * PSF_HALF + 1, H)), slice(max(x0, 0), min(x0 + 2 * PSF_HALF + 1, W))
        sub = pm[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
        region = (labels[ys, xs] != 0) & (labels[ys, xs] != k)
        work[ys, xs] = np.where(region, work[ys, xs] - sub, work[ys, xs])
    # A bright star's halo reaches far beyond the PSF model: its smooth light
    # gradient across a galaxy looks like asymmetry. Subtract the star's
    # radial halo profile (halo_profile) from the other sources' pixels.
    for k in [k for k in bright if k in comps]:
        S = comps[k]
        r = np.hypot(yy - S['py'], xx - S['px'])
        r_max = np.hypot(S['py'] - T['cy'], S['px'] - T['cx']) + 2 * T['r80']
        ri = r.astype(int)
        n_r = int(r_max) + 1
        prof = halo_profile(vis, labels, k, S['py'], S['px'], n_r, sigma)
        r0 = PSF_HALF if stars[k]['model'] is not None else 0
        region = (labels != 0) & (labels != k) & (r > r0) & (ri < n_r)
        work[region] -= prof[ri[region]]
        d_tc = np.hypot(S['py'] - T['cy'], S['px'] - T['cx'])
        r_vis = halo_radius(vis, S['py'], S['px'], sigma, d_tc + 2 * T['r80'], pct=50, level=0.5,
                            keep=labels != t)
        reach = (r_vis - (d_tc - T['r50'])) / max(T['r50'], 1.0)
        # Only a star with spikes and a halo larger than the target can hide
        # it; fainter stars just blend.
        if stars[k]['snr'] < SPIKE_SNR or r_vis < 1.5 * T['r80']:
            continue
        if not reach <= f[FI['star_halo_reach']]:
            f[FI['star_halo_reach']] = reach
        remove_halo_gradient(work, labels, t, T, S['py'], S['px'])

    # Target pixels under a spike that crosses it: the spike's light is
    # replaced by the light of the mirror pixel (about the target's peak),
    # plus noise, so the pair adds only noise to the asymmetries, as a
    # left-out pair would, but the galaxy stays whole. A pixel whose mirror is
    # outside the target is a piece of the spike sticking out of the galaxy and
    # goes to the star (left out); one whose mirror is under the spike too
    # (the spike runs through the centre) stays as it is: the segmentation
    # inside the galaxy is not changed.
    if fill_y:
        fy, fx, fk = np.concatenate(fill_y), np.concatenate(fill_x), np.concatenate(fill_k)
        ok = labels[fy, fx] == t
        fy, fx, fk = fy[ok], fx[ok], fk[ok]
        H, W = vis.shape
        my, mx = 2 * T['py'] - fy, 2 * T['px'] - fx
        inside = (my >= 0) & (my < H) & (mx >= 0) & (mx < W)
        filled = np.zeros(vis.shape, bool)
        filled[fy, fx] = True
        in_t = inside.copy()
        in_t[inside] = labels[my[inside], mx[inside]] == t
        good = in_t.copy()
        good[in_t] = ~filled[my[in_t], mx[in_t]]
        rng = np.random.default_rng(zlib.crc32(vis.tobytes()))
        work[fy[good], fx[good]] = work[my[good], mx[good]] + rng.normal(0.0, np.sqrt(2.0) * sigma, good.sum())
        if (~in_t).any():
            labels[fy[~in_t], fx[~in_t]] = fk[~in_t]
            _remeasure(vis, labels, comps, yy, xx)
            T = comps[t]
    f[FI['n_components']] = 1 + len(others)
    f[FI['n_star_like']] = len(star_like)
    f[FI['n_galaxy_comp']] = len(gal_comps)

    # ---- target alone ----
    rot = Rotator(vis.shape)
    r_ell_t = _ell_radius(yy, xx, T['cy'], T['cx'], T['q'], T['pa'])
    at = asymmetry(work, labels, t, sigma, rot, int(round(2 * T['cy'])), int(round(2 * T['cx'])),
                   r_ell=r_ell_t, r50=T['r50'])
    # Measured however much of the target is left out: in an overlapping pair
    # the companion and its mirror image often hide more than half of it, and
    # the rest still shows whether it is disturbed (t_excl_frac keeps the
    # fraction left out).
    asym_ok = at is not None
    if views is not None and at is not None:
        v = at['valid']
        sh = np.zeros(vis.shape, np.int8)
        sh[v] = at['B'][v].astype(np.int8) - at['B'][at['ry'], at['rx']][v]
        views.update(own=labels == t, light=at['R'].astype(np.float32), shape=sh, outline=at['B'], used=v,
                     cy=at['cy'], cx=at['cx'])
    if at is not None:
        f[FI['t_excl_frac']] = at['excl']
    if asym_ok:
        f[FI['t_A']], f[FI['t_A_outer']], f[FI['t_A_shape']] = at['A'], at['A_outer'], at['A_shape']
        td = tidal_structures(at, r_ell_t, T['r80'], T['r50'], sigma, T['F'], T['npix'])
        f[FI['t_tidal_area']], f[FI['t_tidal_flux']] = td['area'], td['flux']
        f[FI['t_tidal_elong']], f[FI['t_tidal_length']] = td['elong'], td['length']
        f[FI['t_tidal_reach']] = td['reach']
        tw, tw_sd = noise_twin(work, labels, t, at, sigma, rot, r_ell_t, T, zlib.crc32(vis.tobytes()))
        f[FI['x_A_shape_err']] = tw_sd[2]
        real = np.array([at['A'], at['A_outer'], at['A_shape'], td['area'], td['flux']])
        for n, v in zip(('x_A', 'x_A_outer', 'x_A_shape', 'x_tidal_area', 'x_tidal_flux'), real - tw):
            f[FI[n]] = v
    f[FI['f_asym_ok']] = float(asym_ok)
    f[FI['f_trail']] = float(sum(trails) > 0)
    if at is not None:
        Jt = symmetric_fill(work, labels, t, at)
        a1, ph1, a2, ph2, sh = fourier_shift(Jt, T['cy'], T['cx'], r_ell_t, T['r50'], T['r80'])
        f[FI['t_a1']], f[FI['t_shift']] = a1, float(np.hypot(*sh))

    # ---- most star-like companion ----
    f[FI['f_has_companion']] = float(len(others) > 0)
    tested = [k for k in stars if k in comps and np.isfinite(stars[k]['size_ratio'])
              and comps[k]['peak'] >= 5 * sigma]
    if tested:
        # The companion that passed the star test (brightest first); if none
        # did, the most point-like one.
        passed = [k for k in tested if k in star_like]
        ks = (max(passed, key=lambda k: comps[k]['F']) if passed
              else min(tested, key=lambda k: (stars[k]['size_ratio'], stars[k]['psf_likeness'])))
        st, c = stars[ks], comps[ks]
        for n in ('size_ratio', 'psf_likeness', 'core_conc', 'spike_power', 'ring_index', 'n_flat', 'colour'):
            f[FI['s_' + n]] = st[n]
        f[FI['s_sep']] = np.hypot(c['cy'] - T['cy'], c['cx'] - T['cx']) / T['r50']
        f[FI['s_flux_ratio']] = c['F'] / T['F']
        f[FI['f_ring_measured']] = float(np.isfinite(st['ring_index']))
        # Circle radius for the montages: also the component's own size, since a
        # saturated star has a tiny (or NaN) r50 but a large footprint.
        meta[0:3] = c['cx'], c['cy'], float(np.nanmax([2 * c['r50'], np.sqrt(c['npix'] / np.pi), 3.0]))
    else:
        f[FI['f_ring_measured']] = 0.0

    # ---- pair with the strongest tidal index ----
    f[FI['f_has_gal_comp']] = float(len(gal_comps) > 0)
    if gal_comps:
        def theta(k):
            c = comps[k]
            dd = max(np.hypot(c['cy'] - T['cy'], c['cx'] - T['cx']) / T['r50'], 1e-3)
            return np.log10(c['F'] / T['F']) - 3 * np.log10(dd)
        kp = max(gal_comps, key=theta)
        C = comps[kp]
        d = np.hypot(C['cy'] - T['cy'], C['cx'] - T['cx'])
        f[FI['p_sep']] = d / T['r50']
        f[FI['p_flux_ratio']] = C['F'] / T['F']
        f[FI['p_theta']] = theta(kp)
        f[FI['p_bridge']] = bridge_ratio(work, labels, T, C, t, kp, sigma)
        phi_c = np.arctan2(C['cy'] - T['cy'], C['cx'] - T['cx'])
        u = np.array([np.sin(phi_c), np.cos(phi_c)])  # (dy, dx) unit vector towards the companion
        a1_al, a2_al, sh_par, A_list, As_list = [], [], [], [], []
        if at is not None:
            a1_al.append(a1 * np.cos(ph1 - phi_c))
            a2_al.append(a2 * np.cos(2 * (ph2 - phi_c)))
            sh_par.append(float(sh @ u))
            if asym_ok:
                A_list.append(at['A'])
                As_list.append(at['A_shape'])
        r_ell_c = _ell_radius(yy, xx, C['cy'], C['cx'], C['q'], C['pa'])
        ac = asymmetry(work, labels, kp, sigma, rot, int(round(2 * C['cy'])), int(round(2 * C['cx'])),
                       r_ell=r_ell_c, r50=C['r50'])
        if ac is not None:
            # The companion's own disturbance, against its own noise twin.
            tdc = tidal_structures(ac, r_ell_c, C['r80'], C['r50'], sigma, C['F'], C['npix'])
            twc, twc_sd = noise_twin(work, labels, kp, ac, sigma, rot, r_ell_c, C,
                                     zlib.crc32(vis.tobytes()) + 1)
            f[FI['c_x_A_shape']] = ac['A_shape'] - twc[2]
            f[FI['c_x_A_shape_err']] = twc_sd[2]
            f[FI['c_x_tidal_flux']] = tdc['flux'] - twc[4]
        if ac is not None:
            Jc = symmetric_fill(work, labels, kp, ac)
            b1, q1, b2, q2, shc = fourier_shift(Jc, C['cy'], C['cx'], r_ell_c, C['r50'], C['r80'])
            phi_t = phi_c + np.pi                      # direction from the companion to the target
            a1_al.append(b1 * np.cos(q1 - phi_t))
            a2_al.append(b2 * np.cos(2 * (q2 - phi_t)))
            sh_par.append(float(shc @ -u))
            A_list.append(ac['A'])
            As_list.append(ac['A_shape'])
        if a1_al:
            f[FI['p_a1_align']] = max(a1_al)
            f[FI['p_a2_align']] = max(a2_al)
            f[FI['p_shift_par']] = max(sh_par)
        if A_list:
            f[FI['p_A_max']] = max(A_list)
            f[FI['p_A_shape_max']] = max(As_list)
        ft = imgs[:, labels == t].clip(0).sum(axis=1)
        fc = imgs[:, labels == kp].clip(0).sum(axis=1)
        if ft[vis_i] > 0 and ft[red_i] > 0 and fc[vis_i] > 0 and fc[red_i] > 0:
            f[FI['p_dcolour']] = abs(np.log10(ft[red_i] / ft[vis_i]) - np.log10(fc[red_i] / fc[vis_i]))
        meta[3:6] = C['cx'], C['cy'], float(np.nanmax([2 * C['r50'], np.sqrt(C['npix'] / np.pi), 3.0]))
    return f, meta


# --------------------------------------------------------------------------
# Empirical PSF
# --------------------------------------------------------------------------
PSF_MIN_SNR = 50.0


def psf_candidates(imgs, vis_i):
    """Bright, compact, unsaturated companions of one cutout, as background-
    subtracted stamps (n_bands, 25, 25) with NaN where unusable, plus their
    VIS FWHM and peak S/N."""
    imgs = np.where(np.isfinite(imgs), imgs, 0.0).astype(np.float64)
    vis = imgs[vis_i]
    mask = vis > 0
    if mask.sum() < 30:
        return []
    sigma = noise_sigma(vis, mask)
    labels, comps, t = find_components(vis, clean_mask(mask), sigma)
    out = []
    H, W = vis.shape
    for k, c in comps.items():
        if k == t or c['peak'] < PSF_MIN_SNR * sigma:
            continue
        cy, cx = c['py'], c['px']
        if cy < PSF_HALF or cx < PSF_HALF or cy >= H - PSF_HALF or cx >= W - PSF_HALF:
            continue
        own = (labels == k)
        yy, xx = np.indices(vis.shape)
        r = np.hypot(yy - cy, xx - cx)
        if np.count_nonzero(own & (r <= 6) & (vis >= 0.98 * vis[cy, cx])) > 2:
            continue                                  # saturated / flat core
        # Usable: the star's own pixels and the target's pixels around it (the
        # plane fit below removes the target's light); other companions are not.
        usable = stamp(((labels == k) | (labels == t)).astype(float), cy, cx, fill=0) > 0
        if not usable[PSF_HALF - 6:PSF_HALF + 7, PSF_HALF - 6:PSF_HALF + 7].all():
            continue                                  # core must be complete
        st = np.stack([stamp(imgs[b], cy, cx) for b in range(imgs.shape[0])])
        st[:, ~usable] = np.nan
        # Subtract a plane fitted to the outer ring (galaxy light under the star).
        yy2, xx2 = np.indices(usable.shape) - PSF_HALF
        ring = usable & (np.hypot(yy2, xx2) >= 8)
        if ring.sum() >= 10:
            A = np.stack([np.ones(ring.sum()), xx2[ring], yy2[ring]], 1)
            for b in range(st.shape[0]):
                c_, *_ = np.linalg.lstsq(A, st[b][ring], rcond=None)
                st[b] -= c_[0] + c_[1] * xx2 + c_[2] * yy2
        fw = gaussian_fwhm(st[vis_i])
        out.append((st.astype(np.float32), float(fw), float(c['peak'] / sigma)))
    return out


def _centre_and_normalise(st, vis_i):
    """Shift a candidate so its VIS light centre is at the stamp centre and
    normalise it (per band) to unit flux within r <= 6 px."""
    n = st.shape[1]
    yy, xx = np.indices((n, n)) - n // 2
    core = np.hypot(yy, xx) <= 3
    v = np.clip(np.nan_to_num(st[vis_i]), 0, None)
    S = v[core].sum()
    if S <= 0:
        return None
    dy, dx = -(v[core] * yy[core]).sum() / S, -(v[core] * xx[core]).sum() / S
    out = np.empty_like(st, dtype=np.float64)
    ap = np.hypot(yy, xx) <= 6
    for b in range(st.shape[0]):
        ok = np.isfinite(st[b]).astype(float)
        sh = ndimage.shift(np.nan_to_num(st[b]), (dy, dx), order=3, mode='constant')
        okk = ndimage.shift(ok, (dy, dx), order=1, mode='constant') > 0.99
        sh[~okk] = np.nan
        F = np.nansum(sh[ap])
        if not np.isfinite(F) or F <= 0:
            return None
        out[b] = sh / F
    return out


def build_empirical_psf(cands, vis_i, n_bands):
    """Median-stack the candidates on the stellar locus (narrow peak of the
    smallest VIS widths), then restack the half that the first PSF fits best.

    Returns (psf (n_bands, 25, 25) normalised to sum 1, fwhm (n_bands,),
    diagnostics dict)."""
    fw = np.array([c[1] for c in cands]) if cands else np.zeros(0)
    snr = np.array([c[2] for c in cands]) if cands else np.zeros(0)
    good = np.isfinite(fw) & (fw > 0.8) & (fw < 4.0)
    diag = dict(fwhm_all=fw, snr_all=snr, selected=np.zeros(len(fw), bool), mode=np.nan)
    if good.sum() < 3:
        raise RuntimeError(f"Only {int(good.sum())} PSF star candidates found; cannot build the PSF. "
                           "Mark more clusters or use a larger sample.")
    # Stars form a narrow peak at the smallest widths, separate from the much
    # larger galaxy population. Count candidates within +/-8% of each trial
    # width and take the first local maximum (from the narrow side) with at
    # least 5 members.
    grid = np.arange(1.0, 3.5, 0.02)
    counts = np.array([np.count_nonzero(good & (np.abs(fw - w) <= 0.08 * w)) for w in grid], float)
    counts = ndimage.gaussian_filter1d(counts, 2)
    mode = np.nan
    for i in range(1, len(grid) - 1):
        if counts[i] >= 5 and counts[i] >= counts[i - 1] and counts[i] >= counts[i + 1]:
            mode = grid[i]
            break
    if not np.isfinite(mode):
        mode = float(np.min(fw[good]))
    sel = good & (np.abs(fw - mode) <= 0.1 * mode)
    if sel.sum() < 3:
        sel = good & (fw <= 1.2 * mode)
    idx = np.flatnonzero(sel)
    stacks = [s for s in (_centre_and_normalise(cands[i][0].astype(np.float64), vis_i) for i in idx)]
    keep = [i for i, s in zip(idx, stacks) if s is not None]
    stacks = [s for s in stacks if s is not None]
    if len(stacks) < 3:
        raise RuntimeError("Too few usable PSF stars after centring.")
    S = np.stack(stacks)
    psf = np.nanmedian(S, axis=0)
    # Second pass: keep the half of the candidates closest to the first PSF.
    resid = np.array([np.nansum((s[vis_i] - psf[vis_i]) ** 2) / max(np.isfinite(s[vis_i]).sum(), 1) for s in S])
    best = resid <= np.median(resid)
    if best.sum() >= 3:
        psf = np.nanmedian(S[best], axis=0)
        keep = list(np.array(keep)[best])
    psf = np.nan_to_num(psf)
    psf = np.clip(psf, 0, None)
    psf /= psf.sum(axis=(1, 2), keepdims=True)
    fwhm = np.array([gaussian_fwhm(psf[b]) for b in range(n_bands)])
    diag['selected'][keep] = True
    diag['mode'] = mode
    diag['n_used'] = len(keep)
    return psf.astype(np.float64), fwhm, diag
