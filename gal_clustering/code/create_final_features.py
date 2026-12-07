"""
Stage 5 of the pipeline: describe every galaxy as a bag of visual words.

Each galaxy is represented by a histogram counting how many of its patches
fall into each visual word (HAC cluster). The histograms are then TF-IDF
weighted, as in text retrieval: words that occur in almost every galaxy are
down-weighted, and distinctive words are emphasised.

For galaxy g and word w, with tf = number of patches of g in word w:

    weight(g, w) = (1 + log tf) * idf(w),    idf(w) = 1 + log((1 + N) / (1 + df(w)))

where N is the number of galaxies and df(w) the number of galaxies that
contain word w at least once (sklearn ``TfidfTransformer`` with
``sublinear_tf=True`` and ``smooth_idf=True``). Each row is then scaled to unit
L2 length, so galaxies with many patches (large galaxies) and few patches are
compared on the same footing.

Output: a dense (n_galaxies, n_words) float32 matrix, rows in sorted object-id
order, written to FINAL_FEATURE_VECT.npy for Stage 6.
"""
import gc
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer


def _save_dense_npy(matrix, path, block_rows=20_000):
    """Write a CSR matrix as a dense float32 .npy file, ``block_rows`` at a time.

    The file is byte-for-byte what ``np.save(path, matrix.toarray())`` writes,
    but the full dense matrix is never held in memory.
    """
    header = {'descr': np.lib.format.dtype_to_descr(np.dtype(np.float32)),
              'fortran_order': False, 'shape': matrix.shape}
    with open(path, 'wb') as fp:
        np.lib.format.write_array_header_1_0(fp, header)
        for start in range(0, matrix.shape[0], block_rows):
            block = matrix[start:start + block_rows].toarray().astype(np.float32, copy=False)
            block.tofile(fp)
            del block


def count_visual_words(samples_ids, clust1_labels, nr_clust, chunk_size=5_000_000):
    """Count each galaxy's patches per visual word.

    Returns ``(counts, unique_ids)``: a float32 CSR matrix with one row per
    galaxy (rows ordered like the sorted ``unique_ids``) and one column per word.
    """
    nr_clust = int(nr_clust)
    samples_ids = np.asarray(samples_ids)
    clust1_labels = np.asarray(clust1_labels, dtype=np.int32)

    # Every galaxy becomes one row; patches are mapped to their galaxy's row
    # with a binary search in the sorted id list.
    n_patches = len(samples_ids)
    # Unique IDs chunk by chunk (same sorted result as one np.unique call, but
    # without sorting a full copy of the ID array).
    unique_ids = np.unique(np.concatenate([
        np.unique(samples_ids[start:start + chunk_size])
        for start in range(0, n_patches, chunk_size)
    ]))
    num_unique_objects = len(unique_ids)

    # Sparse counts: a galaxy uses only a small fraction of the words, so a
    # dense (n_galaxies x n_words) count matrix would be mostly zeros.
    total_counts = csr_matrix((num_unique_objects, nr_clust), dtype=np.float32)

    for start in range(0, n_patches, chunk_size):
        end = min(start + chunk_size, n_patches)
        rows = np.searchsorted(unique_ids, samples_ids[start:end]).astype(np.int32, copy=False)
        cols = clust1_labels[start:end]
        vals = np.ones(end - start, dtype=np.float32)
        # Building a CSR from (row, col) pairs adds up duplicates, so each
        # (galaxy, word) entry becomes the number of patches with that pair.

        chunk_csr = csr_matrix(
            (vals, (rows, cols)),
            shape=(num_unique_objects, nr_clust),
            dtype=np.float32,
        )
        total_counts = total_counts + chunk_csr
        del rows, cols, vals, chunk_csr

    gc.collect()
    return total_counts, unique_ids


def final_features(run_number, samples_ids, threads, clust1_labels, nr_clust, chunk_size=5_000_000,
                   save_path=None, save_params_path=None):
    """Build the TF-IDF bag-of-visual-words matrix with low peak memory.

    Returns ``(features, object_ids)``. If ``save_path`` is given, the dense
    matrix is written there in blocks and ``features`` is ``None``; otherwise
    ``features`` is the full dense float32 array. If ``save_params_path`` is
    given, the fitted IDF weights are saved there for prediction.
    """
    print(f'model {run_number}: THE FINAL FEATURE VECTOR IS BEING CREATED')

    total_counts, unique_ids = count_visual_words(samples_ids, clust1_labels, nr_clust, chunk_size)

    print(f'model {run_number}: Applying TF-IDF weighting and L2 Normalization...')
    # fit() learns the idf weight of every word from the document frequencies.
    tfidf = TfidfTransformer(norm='l2', sublinear_tf=True)
    tfidf.fit(total_counts)
    if save_params_path is not None:
        np.savez(save_params_path, idf=tfidf.idf_, n_words=int(nr_clust))
    # copy=False re-weights the counts in place instead of copying the matrix.
    tfidf_csr = tfidf.transform(total_counts, copy=False)
    del total_counts, tfidf
    gc.collect()

    if save_path is not None:
        _save_dense_npy(tfidf_csr, save_path)
        final_feature_vect = None
    else:
        final_feature_vect = tfidf_csr.toarray().astype(np.float32, copy=False)
    del tfidf_csr
    gc.collect()

    print(f'model {run_number}: FINAL FEATURE VECTOR CREATED')
    return final_feature_vect, unique_ids