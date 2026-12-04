"""
Stage 2 of the pipeline: build the initial patch feature matrix.

Loads every ``samples_chunk_XXX.npy`` written by the patch extractor into one
array, z-scores each feature, and reduces the dimensionality with PCA, keeping
the components that explain 95% of the variance.
"""
import os
import glob
import gc
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tqdm import tqdm
from sklearn.utils.extmath import svd_flip, stable_cumsum

CHUNK_ROWS = 2_000_000


def standardize_inplace(X, chunk_rows=CHUNK_ROWS):
    """Z-score each column of X in place, chunk by chunk (used by Stage 3)."""
    n_samples, n_features = X.shape

    total = np.zeros(n_features, dtype=np.float64)
    for i in range(0, n_samples, chunk_rows):
        total += X[i:i + chunk_rows].sum(axis=0, dtype=np.float64)
    mean = total / n_samples

    sq_dev = np.zeros(n_features, dtype=np.float64)
    for i in range(0, n_samples, chunk_rows):
        d = X[i:i + chunk_rows].astype(np.float64)
        d -= mean  # in place: avoids a second float64 copy of the chunk
        sq_dev += np.einsum('ij,ij->j', d, d)
        del d
    var = sq_dev / n_samples

    scale = np.sqrt(var)
    eps = 10 * np.finfo(scale.dtype).eps
    scale[scale < eps] = 1.0

    for i in range(0, n_samples, chunk_rows):
        X[i:i + chunk_rows] -= mean
        X[i:i + chunk_rows] /= scale

    return X, mean, scale


def pca_chunked(X, n_components, chunk_rows=CHUNK_ROWS):
    """PCA of a tall-skinny array without copying it."""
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
    """
    print(f'model {run_number}: CREATION OF INITIAL FEATURE VECTOR ...')

    patch_dir = os.path.join(path_model_dir, 'patches')
    sample_files = sorted(glob.glob(os.path.join(patch_dir, 'samples_chunk_*.npy')))
    id_files = sorted(glob.glob(os.path.join(patch_dir, 'samples_object_id_chunk_*.npy')))

    if len(sample_files) == 0:
        raise FileNotFoundError(f"No chunk files found in {patch_dir}.")

    # Read headers to pre-allocate output arrays and compute slice offsets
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

    # Pass 1: Chunk loading + NaN check + Gram matrix accumulation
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

    # Compute standardization parameters and standardized covariance (correlation) matrix
    mean = total / n_total
    cov_pop = (gram - n_total * np.outer(mean, mean)) / n_total
    var = np.maximum(np.diag(cov_pop), 0.0)
    scale = np.sqrt(var)
    eps = 10 * np.finfo(np.float32).eps
    scale[scale < eps] = 1.0

    cov_standardized = (cov_pop * (n_total / max(n_total - 1, 1))) / np.outer(scale, scale)

    eigenvals, eigenvecs = np.linalg.eigh(cov_standardized)
    eigenvals = eigenvals[::-1].copy()
    eigenvecs = eigenvecs[:, ::-1]
    eigenvals[eigenvals < 0.0] = 0.0

    _, components = svd_flip(None, eigenvecs.T.copy(), u_based_decision=False)

    explained_ratio = eigenvals / eigenvals.sum()
    ratio_cumsum = stable_cumsum(explained_ratio)
    n_keep = int(np.searchsorted(ratio_cumsum, 0.95, side="right") + 1)

    components = components[:n_keep]
    explained_ratio = explained_ratio[:n_keep]

    # Fold (x - mean) / scale directly into the float32 projection matrix:
    # ((X - mean) / scale) @ W.T = X @ (W.T / scale) - ((mean / scale) @ W.T)
    proj_matrix = np.ascontiguousarray(components.T / scale[:, None], dtype=np.float32)
    proj_offset = np.ascontiguousarray((mean / scale) @ components.T, dtype=np.float32)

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