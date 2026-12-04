"""
Stage 3 of the pipeline: compress the patch set into a K-Means codebook.

There are far too many patches to run hierarchical clustering on directly, so
they are first summarised by codebook centroids ("nodes"). Each node stands
for a small region of patch-feature space; the nodes are then grouped further
by HAC in ``create_agg_model``.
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

    # Per-node sample count for decaying mini-batch step size: eta_c = 1 / (count_c + 1)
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

            nearest = tree.query(batch, k=1, workers=-1)[1].ravel()

            counts = np.bincount(nearest, minlength=actual_nodes)
            active = np.flatnonzero(counts)

            if active.size > 0:
                sums = np.zeros((actual_nodes, n_features), dtype=np.float64)
                np.add.at(sums, nearest, batch)

                # Mini-batch K-Means per-centroid learning rate update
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

        # EARLY STOPPING CHECK: Measure centroid movement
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
    """
    print(f"model {run_number}: CREATING THE K-MEANS REDUCTION MODEL")

    print(f"model {run_number}: Standardizing PCA features for Euclidean distance calculations...")
    samples, std_mean, std_scale = standardize_inplace(samples)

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