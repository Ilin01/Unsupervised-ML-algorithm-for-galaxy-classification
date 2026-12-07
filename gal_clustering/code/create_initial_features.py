"""
Stage 2 of the pipeline: build the initial patch feature matrix.

Loads every ``samples_chunk_XXX.npy`` written by the patch extractor into one
array, z-scores each feature, and reduces the dimensionality with PCA, keeping
the components that explain 95% of the variance.

Data flow
---------
    patches/samples_chunk_XXX.npy            (n_patches_in_chunk, n_features) float32
    patches/samples_object_id_chunk_XXX.npy  (n_patches_in_chunk,)  owning object id
        -> one (n_patches, n_features) matrix, one row per patch
           (n_features = 50 with 4 ML bands; see patch_extr.py)
        -> z-score every column, project on the PCA axes
        -> (n_patches, n_keep) float32 + the matching object-id array

Memory strategy
---------------
There can be billions of patches, so the matrix is never copied:

* Pass 1 reads each chunk once, stores it in a pre-allocated buffer and adds
  its column sums and Gram matrix (X^T X) to running totals. Mean, variance
  and covariance all follow from those totals, so no second read is needed.
* The standardisation is folded into the PCA projection matrix, and Pass 2
  writes the projected rows back into the front of the same buffer, which is
  then shrunk in place.
"""
import os
import glob
import gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tqdm import tqdm
from sklearn.utils.extmath import svd_flip, stable_cumsum

# Rows processed per block. Bounds the size of the temporary float64 copies
# made while summing / projecting (2e6 rows x 50 features x 8 B = 0.8 GB with 4 bands).
CHUNK_ROWS = 2_000_000


def standardize_inplace(X, chunk_rows=CHUNK_ROWS):
    """Z-score each column of X in place, chunk by chunk (used by Stage 3).

    Two passes (mean first, then the variance around it) are used rather than
    one pass of sum / sum of squares, which loses precision in float32 data.
    Returns X (the same array object) and the mean and scale applied, so the
    identical transform can later be applied to new galaxies.
    """
    n_samples, n_features = X.shape

    # Pass 1: column means (accumulated in float64 for accuracy).
    total = np.zeros(n_features, dtype=np.float64)
    for i in range(0, n_samples, chunk_rows):
        total += X[i:i + chunk_rows].sum(axis=0, dtype=np.float64)
    mean = total / n_samples

    # Pass 2: population variance around that mean (sum of squared deviations).
    sq_dev = np.zeros(n_features, dtype=np.float64)
    for i in range(0, n_samples, chunk_rows):
        d = X[i:i + chunk_rows].astype(np.float64)
        d -= mean  # in place: avoids a second float64 copy of the chunk
        sq_dev += np.einsum('ij,ij->j', d, d)
        del d
    var = sq_dev / n_samples

    scale = np.sqrt(var)
    # A constant column has zero spread; dividing by 1 instead leaves it at 0
    # rather than producing NaN (same convention as sklearn's StandardScaler).
    eps = 10 * np.finfo(scale.dtype).eps
    scale[scale < eps] = 1.0

    # Pass 3: apply (x - mean) / scale in place.
    for i in range(0, n_samples, chunk_rows):
        X[i:i + chunk_rows] -= mean
        X[i:i + chunk_rows] /= scale

    return X, mean, scale


def pca_chunked(X, n_components, chunk_rows=CHUNK_ROWS):
    """PCA of a tall-skinny array without copying it.

    Not used by the pipeline (``create_vect`` does the same thing fused with
    the standardisation); kept as a stand-alone reference implementation.
    The covariance is built from the column sums and the Gram matrix, then
    eigen-decomposed; ``n_components`` in (0, 1) means "keep enough components
    to explain this fraction of the variance", as in sklearn's PCA.
    """
    n_samples, n_features = X.shape

    total = np.zeros(n_features, dtype=np.float64)
    gram = np.zeros((n_features, n_features), dtype=np.float64)
    for i in range(0, n_samples, chunk_rows):
        c = X[i:i + chunk_rows].astype(np.float64)
        total += c.sum(axis=0)
        gram += c.T @ c
    mean = total / n_samples

    cov = (gram - n_samples * np.outer(mean, mean)) / (n_samples - 1)
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    eigenvals = eigenvals[::-1].copy()
    eigenvecs = eigenvecs[:, ::-1]
    eigenvals[eigenvals < 0.0] = 0.0

    _, components = svd_flip(None, eigenvecs.T.copy(), u_based_decision=False)

    explained_variance_ratio = eigenvals / eigenvals.sum()
    if 0 < n_components < 1.0:
        ratio_cumsum = stable_cumsum(explained_variance_ratio)
        n_keep = int(np.searchsorted(ratio_cumsum, n_components, side="right") + 1)
    else:
        n_keep = int(n_components)

    components = components[:n_keep]
    explained_variance_ratio = explained_variance_ratio[:n_keep]

    out = np.empty((n_samples, n_keep), dtype=np.float32)
    for i in range(0, n_samples, chunk_rows):
        c = X[i:i + chunk_rows].astype(np.float64)
        c -= mean
        out[i:i + chunk_rows] = c @ components.T

    return out, n_keep, explained_variance_ratio


def create_vect(run_number, path_model_dir, io_workers=1, save_params_path=None):
    """Load all patch chunks, standardise and PCA-reduce in fused passes.

    If ``save_params_path`` is given, the fitted standardisation + PCA
    projection is saved there so new galaxies can be projected the same way.

    ``io_workers`` > 1 reads the chunk files in parallel threads (useful on
    fast parallel file systems; the default 1 reads them one after another).

    Returns
    -------
    samples_pca : (n_patches, n_keep) float32 array
        Standardised, PCA-projected patch features (one row per patch).
    samples_ids : (n_patches,) array
        The object id each patch row belongs to (same row order).
    """
    print(f'model {run_number}: CREATION OF INITIAL FEATURE VECTOR ...')

    patch_dir = os.path.join(path_model_dir, 'patches')
    sample_files = sorted(glob.glob(os.path.join(patch_dir, 'samples_chunk_*.npy')))
    id_files = sorted(glob.glob(os.path.join(patch_dir, 'samples_object_id_chunk_*.npy')))

    if len(sample_files) == 0:
        raise FileNotFoundError(f"No chunk files found in {patch_dir}.")

    # Both lists are sorted, so samples_chunk_007 pairs with
    # samples_object_id_chunk_007 (same zero-padded index).
    # Read headers to pre-allocate output arrays and compute slice offsets:
    # chunk k fills rows offsets[k] .. offsets[k+1]-1 of the full matrix.
    shapes = [np.load(f, mmap_mode='r').shape for f in sample_files]
    offsets = np.cumsum([0] + [s[0] for s in shapes])
    n_total = int(offsets[-1])
    n_features = shapes[0][1]
    id_dtype = np.load(id_files[0], mmap_mode='r').dtype

    # The buffer is a flat array so that it can be shrunk in place after the PCA
    # projection overwrites it; `samples` is a 2-D view of it.
    buf = np.empty(n_total * n_features, dtype=np.float32)
    samples = buf.reshape(n_total, n_features)
    samples_ids = np.empty(n_total, dtype=id_dtype)

    # Pass 1: Chunk loading + NaN check + Gram matrix accumulation.
    # Each task copies one chunk into its slice of `samples` and returns that
    # chunk's column sums and X^T X; the totals are added up below.
    def _load_and_accumulate(task):
        s_file, i_file, start, end = task
        chunk = np.load(s_file)
        if chunk.dtype != np.float32:
            chunk = chunk.astype(np.float32)

        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite values found in {os.path.basename(s_file)}; PCA cannot be applied.")

        samples[start:end] = chunk
        samples_ids[start:end] = np.load(i_file)

        # Accumulate float64 sum and Gram matrix in bounded sub-blocks
        c_sum = np.zeros(n_features, dtype=np.float64)
        c_gram = np.zeros((n_features, n_features), dtype=np.float64)
        sub_block = 250_000
        for j in range(0, len(chunk), sub_block):
            sub = chunk[j:j + sub_block].astype(np.float64)
            c_sum += sub.sum(axis=0)
            c_gram += sub.T @ sub
            del sub

        return c_sum, c_gram

    tasks = [
        (s_file, i_file, int(offsets[k]), int(offsets[k + 1]))
        for k, (s_file, i_file) in enumerate(zip(sample_files, id_files))
    ]

    total = np.zeros(n_features, dtype=np.float64)
    gram = np.zeros((n_features, n_features), dtype=np.float64)

    n_workers = max(1, min(int(io_workers), len(tasks), os.cpu_count() or 1))
    if n_workers == 1:
        for task in tqdm(tasks, desc="Loading & Accumulating"):
            c_sum, c_gram = _load_and_accumulate(task)
            total += c_sum
            gram += c_gram
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for c_sum, c_gram in tqdm(pool.map(_load_and_accumulate, tasks), total=len(tasks), desc="Loading & Accumulating"):
                total += c_sum
                gram += c_gram

    print(f'model {run_number}: The number of patches extracted is: {len(samples_ids)}')
    print(f'Original feature vector dimensionality: {n_features}')
    print("Standardizing and applying PCA (fused correlation eigendecomposition)...")

    # Compute standardization parameters and standardized covariance (correlation) matrix.
    # Population covariance from the running totals: Cov = (X^T X - n mu mu^T) / n.
    mean = total / n_total
    cov_pop = (gram - n_total * np.outer(mean, mean)) / n_total
    var = np.maximum(np.diag(cov_pop), 0.0)
    scale = np.sqrt(var)
    eps = 10 * np.finfo(np.float32).eps
    scale[scale < eps] = 1.0

    # Covariance of the z-scored data = correlation matrix (with the n-1
    # normalisation sklearn's PCA uses). Its eigenvectors are the PCA axes.
    cov_standardized = (cov_pop * (n_total / max(n_total - 1, 1))) / np.outer(scale, scale)

    # eigh returns ascending eigenvalues; reverse to largest-variance first and
    # clip tiny negative values caused by round-off.
    eigenvals, eigenvecs = np.linalg.eigh(cov_standardized)
    eigenvals = eigenvals[::-1].copy()
    eigenvecs = eigenvecs[:, ::-1]
    eigenvals[eigenvals < 0.0] = 0.0

    # Fix the arbitrary +/- sign of each axis the same way sklearn does, so the
    # projection is reproducible. `components` has one row per PCA axis.
    _, components = svd_flip(None, eigenvecs.T.copy(), u_based_decision=False)

    # Keep the smallest number of components whose cumulative explained
    # variance reaches 95%.
    explained_ratio = eigenvals / eigenvals.sum()
    ratio_cumsum = stable_cumsum(explained_ratio)
    n_keep = int(np.searchsorted(ratio_cumsum, 0.95, side="right") + 1)

    components = components[:n_keep]
    explained_ratio = explained_ratio[:n_keep]

    # Fold (x - mean) / scale directly into the float32 projection matrix:
    # ((X - mean) / scale) @ W.T = X @ (W.T / scale) - ((mean / scale) @ W.T)
    proj_matrix = np.ascontiguousarray(components.T / scale[:, None], dtype=np.float32)
    proj_offset = np.ascontiguousarray((mean / scale) @ components.T, dtype=np.float32)

    # Saved for train_and_predict mode: new galaxies' patches are projected
    # with exactly these numbers (see predict_batches.py).
    if save_params_path is not None:
        np.savez(save_params_path, proj_matrix=proj_matrix, proj_offset=proj_offset,
                 mean=mean, scale=scale, components=components, explained_ratio=explained_ratio)

    # Pass 2: Single fast float32 BLAS sgemm projection
    # The result is written back into the front of the same buffer, so the full
    # input and output matrices never exist side by side. This is safe because
    # n_keep <= n_features: each block is projected into a temporary first, and
    # its output always ends at or before the first row not yet read.
    n_keep = proj_matrix.shape[1]
    for i in range(0, n_total, CHUNK_ROWS):
        block = samples[i:i + CHUNK_ROWS] @ proj_matrix
        block -= proj_offset
        buf[i * n_keep:(i + len(block)) * n_keep] = block.ravel()
        del block

    # Drop the old 2-D view, then give the unused tail back to the OS.
    # refcheck=False is safe: `samples` was the only view of `buf`.
    del samples
    gc.collect()
    buf.resize(n_total * n_keep, refcheck=False)
    samples_pca = buf.reshape(n_total, n_keep)

    print(f"PCA complete. Reduced to {n_keep} components capturing {np.sum(explained_ratio) * 100:.2f}% variance.")
    return samples_pca, samples_ids