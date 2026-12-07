"""
Stage 6 of the pipeline: final morphological clustering of the galaxies.

Steps:
1. Load the per-object TF-IDF vectors and object IDs.
2. Reduce them with TruncatedSVD, choosing the number of dimensions
   automatically at the "knee" of the cumulative explained-variance curve.
3. L2-normalise, so Euclidean K-Means behaves like cosine-similarity clustering.
4. Sweep the number of clusters k from 150 to 500 (step 10) with
   Mini-Batch K-Means and pick the k with the highest silhouette score.
5. Fit a full K-Means with that k, compute a per-object silhouette value,
   and save the labels merged with the input catalogue.

Outputs (in path_model_dir)
---------------------------
* silhouette_curve_model_<run>.png      - silhouette score versus k
* id_label_featureVect_model_<run>.npz  - object_id, labels, silhouette_score,
                                          features (the TF-IDF vectors)
* final_morph_clust<run>.npz            - the input catalogue columns plus
                                          labels and silhouette_score
"""
import gc
import os
import numpy as np
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display; must be set before pyplot is imported
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score as score, pairwise_distances
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer


def auto_truncated_svd(feature_matrix, max_search_comps=500, min_comps=30, fit_sample_size=200000, transform_chunk_size=100000,
                       return_components=False):
    """
    Fits SVD on a subsample up to max_search_comps to locate the 'knee' where
    morphological signal flattens into background noise, then projects all
    samples onto the top optimal_k components in memory-safe chunks.

    With ``return_components=True`` the projection matrix (n_features x
    optimal_k, float32) is returned as a fourth value.

    Knee detection: the cumulative explained variance c(k) rises quickly for
    the first components and then flattens. Both k and c(k) are rescaled to
    [0, 1] over k = min_comps .. upper_bound, and the knee is the k where the
    curve lies furthest above the straight line joining its two ends, i.e.
    argmax(c_norm - k_norm). Components beyond it add little variance each.

    Returns ``(projected, optimal_k, retained_var)`` where ``projected`` is the
    (n_samples, optimal_k) float32 projection of every row and
    ``retained_var`` the fraction of variance those components explain.
    """
    n_samples, n_features = feature_matrix.shape
    # TruncatedSVD can return at most min(n_samples, n_features) - 1 components.
    hard_limit = min(n_samples - 1, n_features - 1)
    upper_bound = min(max_search_comps, hard_limit)

    # The SVD axes are learned on a random subsample of at most fit_sample_size
    # galaxies (enough to pin down the main directions, and much cheaper).
    n_fit = min(n_samples, int(fit_sample_size))
    if n_fit < n_samples:
        rng = np.random.default_rng(42)
        fit_idx = rng.choice(n_samples, size=n_fit, replace=False)
        # feature_matrix may be memory-mapped, so read the rows in file order
        # (random reads are slow) and place each one where fit_idx wants it.
        fit_matrix = np.empty((n_fit, n_features), dtype=np.float32)
        order = np.argsort(fit_idx)
        for start in range(0, n_fit, 20000):
            dest = order[start:start + 20000]
            fit_matrix[dest] = feature_matrix[fit_idx[dest]]
        del fit_idx, order, dest
        print(f"Scanning top {upper_bound} SVD components on {n_fit:,} sampled objects to locate the knee...")
    else:
        fit_matrix = np.array(feature_matrix, dtype=np.float32)  # in RAM; at most fit_sample_size rows
        print(f"Scanning top {upper_bound} SVD components across all {n_fit:,} objects to locate the knee...")

    svd = TruncatedSVD(
        n_components=upper_bound,
        algorithm="randomized",
        n_iter=5,
        random_state=42,
    )
    svd.fit(fit_matrix)
    del fit_matrix
    gc.collect()

    cum_var = np.cumsum(svd.explained_variance_ratio_)

    # Knee search over k = min_c .. upper_bound - 1 (see the docstring).

    min_c = min(min_comps, max(1, upper_bound - 1))
    x = np.arange(min_c, upper_bound)
    y = cum_var[min_c:upper_bound]

    if len(x) > 1 and (x[-1] - x[0]) > 0:
        x_norm = (x - x[0]) / (x[-1] - x[0])
        y_norm = (y - y[0]) / (y[-1] - y[0]) if (y[-1] - y[0]) > 0 else np.zeros_like(y)
        optimal_k = int(x[np.argmax(y_norm - x_norm)])
    else:
        optimal_k = int(min_c)

    optimal_k = max(1, min(optimal_k, upper_bound))
    retained_var = float(cum_var[optimal_k - 1])

    # Project all samples onto only the top optimal_k right-singular vectors (V_k^T)
    # in chunks so we never allocate a full (n_samples, upper_bound) matrix.
    components_k = np.ascontiguousarray(svd.components_[:optimal_k].T, dtype=np.float32)  # (n_features, optimal_k)
    del svd
    gc.collect()

    svd_optimal = np.empty((n_samples, optimal_k), dtype=np.float32)
    for start in range(0, n_samples, transform_chunk_size):
        end = min(start + transform_chunk_size, n_samples)
        chunk = np.asarray(feature_matrix[start:end], dtype=np.float32)
        svd_optimal[start:end] = chunk @ components_k
        del chunk

    if return_components:
        return svd_optimal, optimal_k, retained_var, components_k

    del components_k
    gc.collect()

    return svd_optimal, optimal_k, retained_var


def label_centroids(features, labels):
    """Float32 mean of the members of every cluster (used by the silhouette).

    Labels are assumed to be 0 .. n_clusters-1; returns (n_clusters, n_features).
    """
    n_features = features.shape[1]
    n_clusters = len(np.unique(labels))

    centroids = np.zeros((n_clusters, n_features), dtype=np.float32)
    counts = np.bincount(labels, minlength=n_clusters)
    np.add.at(centroids, labels, features)
    valid = counts > 0
    centroids[valid] /= counts[valid, None]
    return centroids


def compute_fast_per_sample_silhouette(features, labels, chunk_size=50000, centroids=None):
    """Memory-safe chunked centroid-based silhouette approximation in float32.

    By default the centroids are the means of ``features`` per label. For new
    galaxies, pass the training ``centroids`` instead.

    The exact silhouette of a galaxy uses its mean distance to every other
    galaxy of its own cluster (a) and of the nearest other cluster (b), which
    needs all N^2 pairwise distances. Here each cluster is replaced by its
    centroid instead:

        a = distance to the centroid of its own cluster
        b = distance to the nearest other centroid
        s = (b - a) / max(a, b)            in [-1, 1]

    s close to 1: the galaxy sits well inside its cluster; s near 0: it lies
    between two clusters; s < 0: another centroid is closer than its own.
    The montages use s to rank galaxies within a cluster.
    """
    n_samples = features.shape[0]
    if centroids is None:
        centroids = label_centroids(features, labels)

    sil_scores = np.empty(n_samples, dtype=np.float32)
    row_arange_cache = {}

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        n_chunk = end - start
        chunk_data = features[start:end]
        chunk_lbls = labels[start:end]

        # n_jobs=None: one call instead of one thread per core. n_jobs=-1 started
        # 256 threads that all called OpenBLAS at once on a 256-core node, which
        # exceeds OpenBLAS's compiled thread limit. Distances are the same.
        dists = pairwise_distances(chunk_data, centroids, metric="euclidean", n_jobs=None)
        rows = row_arange_cache.get(n_chunk)
        if rows is None:
            rows = np.arange(n_chunk)
            row_arange_cache[n_chunk] = rows

        # a: distance to own centroid. Masking that entry with inf leaves the
        # nearest *other* centroid as the row minimum (b).
        a = dists[rows, chunk_lbls]
        dists[rows, chunk_lbls] = np.inf
        b = np.min(dists, axis=1)

        denom = np.maximum(a, b)
        sil_scores[start:end] = np.where(denom > 0.0, (b - a) / denom, 0.0).astype(np.float32)
        del dists, a, b, denom, chunk_data, chunk_lbls

    return sil_scores


def kmeans_model(run_number, path_model_dir, threads, object_catalogue, save_params_dir=None):
    """Cluster the galaxies and attach the labels to the catalogue.

    If ``save_params_dir`` is given, the fitted SVD projection, the K-Means
    model and the silhouette centroids are saved there for prediction.

    Reads FINAL_OBJECT_IDS.npy and FINAL_FEATURE_VECT.npy written by Stage 5
    (rows in the same order) and deletes them once the two final .npz files are
    saved. Returns the input catalogue merged with ``labels`` and
    ``silhouette_score`` (inner join on object_id).
    """
    print(f"model {run_number}: THE FINAL MORPHOLOGICAL CLUSTERS ARE BEING CREATED")

    FINAL_OBJECT_IDS = np.load(os.path.join(path_model_dir, "FINAL_OBJECT_IDS.npy"))
    # Memory-mapped: rows are read from disk on demand, never all copied to the heap.
    feature_path = os.path.join(path_model_dir, "FINAL_FEATURE_VECT.npy")
    FINAL_FEATURE_VECT = np.load(feature_path, mmap_mode="r")

    # --- SVD Compression via Auto-Knee Detection ---
    print(f"model {run_number}: Compressing TF-IDF features using Auto-Tuned TruncatedSVD...")
    if save_params_dir is not None:
        X_comp, optimal_dims, explained_var, svd_components = auto_truncated_svd(
            FINAL_FEATURE_VECT, return_components=True)
    else:
        X_comp, optimal_dims, explained_var = auto_truncated_svd(FINAL_FEATURE_VECT)
    # Unmap the file during the sweep; it is mapped again for the final save.
    del FINAL_FEATURE_VECT
    gc.collect()

    print(f"Auto-SVD detected structural noise floor after {optimal_dims} dimensions.")
    print(f"SVD retained {explained_var * 100:.1f}% of core morphological variance in {optimal_dims} dimensions.")

    # L2 Normalization ensures K-Means (Euclidean) aligns with Cosine similarity
    print(f"model {run_number}: L2-Normalizing features to align K-Means with Cosine metrics...")
    normalizer = Normalizer(norm="l2", copy=False)
    X_comp = normalizer.fit_transform(X_comp).astype(np.float32, copy=False)
    del normalizer

    # --- Automated Silhouette Sweep for Optimal Clusters ---
    # For every k, a fast Mini-Batch K-Means is fitted and its mean silhouette
    # score is estimated on a random 10k-galaxy sample (the exact score is
    # O(N^2)). The k with the highest score is used for the final model.
    lower_clust_lim = 150
    higher_clust_lim = 500
    step = 10
    cluster_counts = np.arange(lower_clust_lim, higher_clust_lim + step, step)
    silhouette_scores = []

    print(f"Running automated Silhouette Score sweep ({lower_clust_lim} to {higher_clust_lim})...")
    for k in cluster_counts:
        sweep_kmeans = MiniBatchKMeans(
            n_clusters=int(k),
            random_state=42,
            n_init="auto",
            batch_size=8192,
        )
        sweep_labels = sweep_kmeans.fit_predict(X_comp)

        score_val = score(
            X_comp,
            sweep_labels,
            metric="euclidean",
            sample_size=10000,
            random_state=42,
        )
        silhouette_scores.append(score_val)
        del sweep_kmeans, sweep_labels
        print(f"model {run_number}: clusters: {k} | Silhouette Score: {score_val:.4f}")

    optimal_idx = int(np.argmax(silhouette_scores))
    optimal_clusters = int(cluster_counts[optimal_idx])

    print(f"\n>>> AUTOMATED MICRO-CLUSTER TUNING RESULT <<<")
    print(f"The absolute peak of mathematical cluster cohesion found at: {optimal_clusters} clusters.")

    # --- Save Plot of the Silhouette Curve ---
    plt.figure(figsize=(10, 6))
    plt.plot(cluster_counts, silhouette_scores, marker="o", linestyle="-", color="b", label="Silhouette Score")
    plt.axvline(x=optimal_clusters, color="r", linestyle="--", label=f"Optimal k={optimal_clusters}")
    plt.title("Silhouette Score For Optimal Micro-Clusters")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score (Higher is Better)")
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(path_model_dir, f"silhouette_curve_model_{run_number}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved Silhouette curve plot to: {plot_path}")

    # --- Final Clustering ---
    print(f"Running final KMeans model with {optimal_clusters} clusters...")
    # Full-batch K-Means (k-means++ initialisation, one run, fixed seed) on all
    # galaxies gives the final, more accurate cluster assignment.
    kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init="auto")
    clust2_labels = kmeans.fit_predict(X_comp).astype(np.int32, copy=False)

    print("Calculating final silhouette metrics...")
    try:
        sil_score_for_model = score(
            X_comp,
            clust2_labels,
            metric="euclidean",
            sample_size=20000,
            random_state=42,
        )
        print(f"model {run_number}: Final silhouette score at optimal k: {sil_score_for_model:.3f}")

        sil_scores_per_sample = compute_fast_per_sample_silhouette(X_comp, clust2_labels)
    except Exception as e:
        print(f"CRITICAL: Failed calculating silhouette metrics: {e}. Falling back to zeros.")
        sil_scores_per_sample = np.zeros(len(FINAL_OBJECT_IDS), dtype=np.float32)

    # train_and_predict mode: everything needed to label new galaxies later.
    if save_params_dir is not None:
        joblib.dump(kmeans, os.path.join(save_params_dir, "stage6_kmeans.joblib"))
        np.savez(
            os.path.join(save_params_dir, "stage6_svd_kmeans.npz"),
            svd_components=svd_components,
            kmeans_centers=kmeans.cluster_centers_,
            sil_centroids=label_centroids(X_comp, clust2_labels),
            optimal_clusters=optimal_clusters,
        )
        del svd_components

    del X_comp, kmeans
    gc.collect()

    FINAL_FEATURE_VECT = np.load(feature_path, mmap_mode="r")

    # Save exact object IDs without float32/float64 precision loss
    np.savez(
        os.path.join(path_model_dir, f"id_label_featureVect_model_{run_number}.npz"),
        object_id=FINAL_OBJECT_IDS,
        labels=clust2_labels.astype(np.int32, copy=False),
        silhouette_score=sil_scores_per_sample.astype(np.float32, copy=False),
        features=FINAL_FEATURE_VECT.astype(np.float32, copy=False),
    )
    del FINAL_FEATURE_VECT
    gc.collect()

    df2 = pd.DataFrame({
        "object_id": FINAL_OBJECT_IDS,
        "labels": clust2_labels,
        "silhouette_score": sil_scores_per_sample,
    })
    del FINAL_OBJECT_IDS, clust2_labels, sil_scores_per_sample

    obj_catalogue = pd.merge(df2, object_catalogue, on="object_id")
    del df2
    gc.collect()

    np.savez_compressed(
        os.path.join(path_model_dir, f"final_morph_clust{run_number}.npz"),
        **{col: obj_catalogue[col].values for col in obj_catalogue.columns},
    )

    # The intermediate Stage 5 files are now contained in
    # id_label_featureVect_model_<run>.npz (features, object_id); remove them
    # to free disk space once both final files are on disk.
    final_files = [os.path.join(path_model_dir, f"id_label_featureVect_model_{run_number}.npz"),
                   os.path.join(path_model_dir, f"final_morph_clust{run_number}.npz")]
    if all(os.path.exists(f) for f in final_files):
        for tmp_file in (feature_path, os.path.join(path_model_dir, "FINAL_OBJECT_IDS.npy")):
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
                print(f"model {run_number}: removed intermediate file {tmp_file}")

    print(f"model {run_number}: THE FINAL CLUSTERING IS FINISHED")
    return obj_catalogue