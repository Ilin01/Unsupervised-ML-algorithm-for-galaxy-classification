"""
Stage 3 of the pipeline: compress the patch set into a K-Means codebook.

There are far too many patches to run hierarchical clustering on directly, so
they are first summarised by codebook centroids ("nodes"). Each node stands
for a small region of patch-feature space; the nodes are then grouped further
by HAC in ``create_agg_model``.

Algorithm (a mini-batch K-Means written for very large data)
-----------------------------------------------------------
1. Start from ``max_nodes`` randomly chosen patches as the centroids.
2. Each epoch draws a random subset of patches and walks through it in
   batches. For every batch:
     * a cKDTree built on the centroids finds each patch's nearest centroid
       (multi-threaded, much faster than brute-force distances for 500k nodes);
     * every centroid that received patches moves towards their mean by a
       running-average step eta = n / (N + n), where n is the number of
       patches it got in this batch and N the number it got before. So a
       centroid is always the mean of every patch ever assigned to it;
     * centroids that have never received a patch are re-seeded on random
       patches of the batch, so no node is wasted.
3. Stop when the 99th percentile of the centroid shifts between two epochs
   stays below 0.01 (in standardised units) for 2 epochs in a row, or after
   100 epochs.

The random generator is seeded (42), so a run on the same patch matrix in the
same order gives the same codebook.
"""
import gc
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from create_initial_features import standardize_inplace


def reduce_dataset_kmeans(
    data_init,
    max_nodes,
    batch_size=500000,
    samples_per_epoch=5_000_000,
    run_number=0,
):
    """Fit ``max_nodes`` centroids by repeated epochs of multi-core ``cKDTree``
    nearest-centroid assignment over random patch subsamples, with early stopping.

    Parameters
    ----------
    data_init : (n_patches, n_dims) array or DataFrame
        Standardised PCA features of every patch.
    max_nodes : int
        Number of centroids (codebook size).
    batch_size : int
        Patches assigned per centroid update.
    samples_per_epoch : int
        Patches drawn (without replacement) in each epoch.

    Returns
    -------
    centers : (max_nodes, n_dims) float32 array
    """
    effective_batch_size = max(int(batch_size), 1)

    print(f"Model {run_number}: Initializing cKDTree K-Means with {max_nodes} nodes...")

    data_values = data_init.values if isinstance(data_init, pd.DataFrame) else np.asarray(data_init)
    total_samples, n_features = data_values.shape
    epoch_samples = min(total_samples, max(int(samples_per_epoch), effective_batch_size))
    rng = np.random.default_rng(42)

    # Random centroid initialization from the dataset
    init_idx = rng.choice(total_samples, size=min(int(max_nodes), total_samples), replace=False)
    centers = np.array(data_values[init_idx], dtype=np.float32, copy=True)
    actual_nodes = len(centers)

    # Per-node count N of patches assigned so far; it sets the decaying step
    # size eta = n / (N + n) used below.
    del init_idx
    node_counts = np.zeros(actual_nodes, dtype=np.float64)

    epochs = 100
    previous_centers = None
    no_improvement_count = 0

    for epoch in range(epochs):
        print(f"--- Epoch {epoch + 1}/{epochs} ({epoch_samples:,} patches) ---")

        if epoch_samples < total_samples:
            indices = rng.choice(total_samples, size=epoch_samples, replace=False)
        else:
            indices = rng.permutation(total_samples)

        tree = cKDTree(centers)

        for i in range(0, epoch_samples, effective_batch_size):
            batch_idx = indices[i : i + effective_batch_size]
            batch = np.asarray(data_values[batch_idx], dtype=np.float32)

            # Index of the nearest centroid of every patch (workers=-1: all cores).
            nearest = tree.query(batch, k=1, workers=-1)[1].ravel()

            counts = np.bincount(nearest, minlength=actual_nodes)
            active = np.flatnonzero(counts)

            if active.size > 0:
                # Sum of the patches assigned to each centroid in this batch.
                sums = np.zeros((actual_nodes, n_features), dtype=np.float64)
                np.add.at(sums, nearest, batch)

                # Mini-batch K-Means per-centroid learning rate update:
                # new centre = (N * old centre + n * batch mean) / (N + n),
                # i.e. the running mean of all patches the node has seen.
                eta = counts[active] / (node_counts[active] + counts[active])
                node_counts[active] += counts[active]

                batch_means = sums[active] / counts[active, None]
                centers[active] = ((1.0 - eta[:, None]) * centers[active] + eta[:, None] * batch_means).astype(np.float32)
                del sums, eta, batch_means

            # Re-seed any completely empty centroids from random patches in the batch
            dead = np.flatnonzero(node_counts == 0)
            if dead.size > 0:
                reseed_idx = rng.choice(len(batch), size=dead.size, replace=dead.size > len(batch))
                centers[dead] = batch[reseed_idx]
                del reseed_idx

            del batch, batch_idx, nearest, counts, active, dead

        # The tree holds its own float64 copy of the centres; free it and the
        # epoch's index array before the convergence check.
        del tree, indices

        # EARLY STOPPING CHECK: Measure centroid movement.
        # The 99th percentile (rather than the maximum) ignores the few
        # centroids that keep jumping, e.g. ones just re-seeded.
        if previous_centers is not None:
            shifts = np.linalg.norm(centers - previous_centers, axis=1)
            p99_center_shift = np.percentile(shifts, 99)
            del shifts

            if p99_center_shift < 0.01:
                no_improvement_count += 1
                print(f"Model {run_number}: Centroids stabilized (99th % shift: {p99_center_shift:.5f}).")
            else:
                no_improvement_count = 0
                print(f"Model {run_number}: Centroids still shifting (99th % shift: {p99_center_shift:.5f}).")

            if no_improvement_count >= 2:
                print(f"Model {run_number}: Early stopping triggered at epoch {epoch + 1}.")
                break

        previous_centers = np.copy(centers)

    del previous_centers, node_counts
    gc.collect()

    print(f"Model {run_number}: K-Means Training Complete.")
    return centers


def optimized_model(run_number, samples, max_nodes=500000, save_params_path=None):
    """Re-standardise the PCA features and build the K-Means codebook.

    If ``save_params_path`` is given, the codebook nodes and the
    standardisation mean/scale are saved there for prediction.

    The PCA components have very different variances (the first carries the
    most), so they are z-scored again first; otherwise the Euclidean distances
    used by K-Means would be dominated by the first few components.

    Returns the codebook ``nodes`` and ``samples`` (standardised in place, so
    it is the same array object that was passed in).
    """
    print(f"model {run_number}: CREATING THE K-MEANS REDUCTION MODEL")

    print(f"model {run_number}: Standardizing PCA features for Euclidean distance calculations...")
    samples, std_mean, std_scale = standardize_inplace(samples)

    # Every batch has at least as many patches as there are nodes, and an
    # epoch covers about 10 patches per node.
    batch_size = max(500000, max_nodes)
    samples_per_epoch = max(5_000_000, max_nodes * 10)

    nodes = reduce_dataset_kmeans(
        samples,
        max_nodes=max_nodes,
        batch_size=batch_size,
        samples_per_epoch=samples_per_epoch,
        run_number=run_number,
    )

    if save_params_path is not None:
        np.savez(save_params_path, nodes=nodes, std_mean=std_mean, std_scale=std_scale)

    print(f"model {run_number}: THE REDUCTION MODEL HAS BEEN CREATED")
    return nodes, samples