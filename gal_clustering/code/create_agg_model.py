"""
Stage 4 of the pipeline: group the codebook nodes into "visual words".

The Stage 3 codebook has hundreds of thousands of nodes, which is far more
than a useful vocabulary. Here they are merged into ``nr_hac_clusters`` words
with Ward hierarchical agglomerative clustering (HAC): starting from one
cluster per node, the two clusters whose merger increases the within-cluster
sum of squares (WCSS) the least are merged, again and again, until
``nr_hac_clusters`` remain.

Full Ward HAC on N nodes needs all N^2 pairwise distances, which is impossible
here. A k-nearest-neighbour connectivity graph restricts merges to clusters
that are neighbours in the graph, which makes it feasible and keeps every word
a compact region of feature space. k is chosen automatically
(``select_optimal_knn_ward``):

    1. the smallest k whose graph is connected (so no group of nodes is cut
       off and forced into its own word);
    2. k is then increased while it still lowers the final WCSS by >= 1%.

Finally every patch takes the word of its nearest codebook node.
"""
import gc
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import pairwise_distances_argmin
from tqdm import tqdm
from scipy.spatial import cKDTree


def _build_knn_connectivity(indices, n_nodes, k):
    """Slice a symmetric sparse k-NN connectivity matrix from precomputed neighbor indices.

    ``indices`` holds each node's neighbours sorted from nearest to farthest,
    so its first k columns are the k-NN graph for any k up to its width. The
    graph is symmetrised (A + A^T) / 2 because "i is a neighbour of j" does not
    imply the reverse, and HAC needs an undirected graph.
    """
    max_k = indices.shape[1]
    if k < max_k:
        sub_indices = indices[:, :k].ravel()
    else:
        sub_indices = indices.ravel()

    # CSR layout with exactly k entries per row: row i's entries are at
    # positions i*k .. (i+1)*k - 1.
    indptr = np.arange(0, (n_nodes + 1) * k, k, dtype=np.int64)
    data = np.ones(n_nodes * k, dtype=np.float32)
    conn = csr_matrix((data, sub_indices, indptr), shape=(n_nodes, n_nodes))
    return 0.5 * (conn + conn.T)


def _compute_wcss(nodes, labels, n_clusters):
    """Compute exact Within-Cluster Sum of Squares (Ward's objective).

    WCSS = sum over nodes of |node - centroid of its cluster|^2. Lower means
    tighter clusters; it is used to compare HAC runs with different k.
    """
    X = np.asarray(nodes, dtype=np.float64)
    counts = np.bincount(labels, minlength=n_clusters)
    centroids = np.zeros((n_clusters, X.shape[1]), dtype=np.float64)
    np.add.at(centroids, labels, X)
    valid = counts > 0
    centroids[valid] /= counts[valid, None]
    diff = X - centroids[labels]
    return float(np.einsum("ij,ij->", diff, diff))


def select_optimal_knn_ward(
    nodes,
    nr_hac_clusters,
    threads,
    k_candidates=(10, 15, 20, 30, 40, 50, 75, 100),
    min_giant_comp_frac=0.999,
    wcss_tol=0.01,
):
    """Find the smallest n_neighbors that keeps the graph connected and converges in Ward WCSS.

    Parameters
    ----------
    nodes : (n_nodes, n_dims) array
        The Stage 3 codebook.
    nr_hac_clusters : int
        Number of visual words wanted.
    k_candidates : tuple of int
        n_neighbors values to try, in increasing order.
    min_giant_comp_frac : float
        Fallback if no k gives one connected component: accept a k whose
        largest component holds at least this fraction of the nodes.
    wcss_tol : float
        Stop increasing k once the relative WCSS gain falls below this.

    Returns
    -------
    best_k, best_labels (word of every node), best_n_clusters
    """
    n_nodes = len(nodes)
    candidates = sorted(set(k for k in k_candidates if 1 <= k < n_nodes))
    max_k = candidates[-1]

    # 1. Run nearest-neighbor search ONCE at max_k, sorted by distance per row.
    # Every smaller k is then just the first k columns of this table.
    print(f"Building base {max_k}-NN distance graph to evaluate k={candidates}...")
    dist_graph = kneighbors_graph(
        nodes,
        n_neighbors=max_k,
        mode="distance",
        include_self=False,
        n_jobs=threads,
    )
    raw_indices = dist_graph.indices.reshape(n_nodes, max_k)
    raw_dists = dist_graph.data.reshape(n_nodes, max_k)
    order = np.argsort(raw_dists, axis=1)
    sorted_indices = np.take_along_axis(raw_indices, order, axis=1)
    del dist_graph, raw_indices, raw_dists, order

    # 2. Fast connectivity scan across all candidates (cheap: no HAC fit).
    conn_results = []
    for k in candidates:
        conn = _build_knn_connectivity(sorted_indices, n_nodes, k)
        n_comp, comp_labels = connected_components(conn, directed=False)
        giant_frac = float(np.bincount(comp_labels).max() / n_nodes)
        conn_results.append((k, n_comp, giant_frac))
        del conn, comp_labels
        print(f"  k={k:3d} -> connected_components={n_comp}, giant_component={giant_frac * 100:.3f}%")

    # Pick the smallest k with a single component (or >= min_giant_comp_frac if extreme outliers exist)
    valid_k = [k for k, n_comp, frac in conn_results if n_comp == 1]
    if not valid_k:
        valid_k = [k for k, n_comp, frac in conn_results if frac >= min_giant_comp_frac]
    start_k = valid_k[0] if valid_k else candidates[-1]

    start_idx = candidates.index(start_k)
    search_list = candidates[start_idx:]
    print(f"Connectivity threshold reached at k={start_k}. Checking Ward WCSS convergence...")

    # 3. Fit Ward HAC starting at start_k and stop once WCSS improvement plateaus.
    # A larger k gives HAC more merge options (lower WCSS) but costs more time
    # and memory, so the first k after which the gain is < wcss_tol is kept.
    best_k = start_k
    best_n_clusters = None
    best_labels = None
    prev_wcss = None

    for k in search_list:
        conn = _build_knn_connectivity(sorted_indices, n_nodes, k)
        clusterer = AgglomerativeClustering(
            n_clusters=nr_hac_clusters,
            linkage="ward",
            connectivity=conn,
        )
        labels = clusterer.fit_predict(nodes)
        n_clusters = clusterer.n_clusters_
        # The fitted model keeps the whole merge tree and the connectivity
        # graph; only the labels are needed, so drop both before the next fit.
        del clusterer, conn
        gc.collect()
        wcss = _compute_wcss(nodes, labels, n_clusters)

        if prev_wcss is None:
            print(f"  k={k:3d} -> Ward WCSS={wcss:.2f} (baseline)")
            best_k, best_n_clusters, best_labels, prev_wcss = k, n_clusters, labels, wcss
        else:
            rel_gain = (prev_wcss - wcss) / prev_wcss
            print(f"  k={k:3d} -> Ward WCSS={wcss:.2f} (improvement: {rel_gain * 100:.2f}%)")
            if rel_gain >= wcss_tol:
                best_k, best_n_clusters, best_labels, prev_wcss = k, n_clusters, labels, wcss
            else:
                print(f"Ward objective converged (< {wcss_tol * 100:.1f}% gain). Selecting k={best_k}.")
                break

    return best_k, best_labels, best_n_clusters


def agg_model(run_number, threads, nr_hac_clusters, nodes, scaled_samples, samples_ids, n_neighbors="auto",
              save_params_path=None):
    """HAC of the codebook nodes, then label every patch by its nearest node.

    If ``save_params_path`` is given, the visual word of every node is saved there.

    Parameters
    ----------
    nodes : (n_nodes, n_dims) array
        Codebook from Stage 3.
    scaled_samples : (n_patches, n_dims) array
        Standardised PCA features of every patch (same space as ``nodes``).
    samples_ids : array
        Object id of every patch (not used here; kept for the call signature).
    n_neighbors : "auto" | None | int
        k of the connectivity graph; "auto"/None selects it automatically.

    Returns
    -------
    clust1_labels : (n_patches,) int32
        Visual word (0 .. n_clusters-1) of every patch.
    n_clusters : int
        Number of visual words.
    """
    print(f"model {run_number}: CONSTRAINED AGG CLUSTERING HAS STARTED ({len(nodes)} nodes)")

    # 1. Cluster codebook nodes into visual words (auto-tuning n_neighbors if requested)
    if n_neighbors == "auto" or n_neighbors is None:
        best_k, node_labels, n_clusters = select_optimal_knn_ward(
            nodes=nodes,
            nr_hac_clusters=nr_hac_clusters,
            threads=threads,
        )
        print(f"model {run_number}: Optimal n_neighbors={best_k} selected.")
    else:
        connectivity = kneighbors_graph(
            nodes,
            n_neighbors=int(n_neighbors),
            include_self=False,
            n_jobs=threads,
        )
        connectivity = 0.5 * (connectivity + connectivity.T)
        clusterer = AgglomerativeClustering(
            n_clusters=nr_hac_clusters,
            linkage="ward",
            connectivity=connectivity,
        )
        node_labels = clusterer.fit_predict(nodes)
        n_clusters = clusterer.n_clusters_
        del clusterer, connectivity

    gc.collect()

    if save_params_path is not None:
        np.savez(save_params_path, node_labels=node_labels, n_clusters=int(n_clusters))

    # 2. Assign every patch to the cluster of its nearest node using multi-core cKDTree
    # (in batches of 1M patches to bound the temporary memory).
    clust1_labels = np.empty(len(scaled_samples), dtype=np.int32)
    batch_size = 1_000_000
    nodes_f32 = np.asarray(nodes, dtype=np.float32)
    tree = cKDTree(nodes_f32)

    for i in tqdm(range(0, len(scaled_samples), batch_size), desc="Assigning Labels"):
        batch = np.asarray(scaled_samples[i : i + batch_size], dtype=np.float32)
        closest_node_indices = tree.query(batch, k=1, workers=-1)[1]
        clust1_labels[i : i + batch_size] = node_labels[closest_node_indices.ravel()]
        del batch, closest_node_indices

    del tree, nodes_f32, node_labels
    gc.collect()

    print(f"model {run_number}: CONSTRAINED AGG CLUSTERING HAS FINISHED")
    return clust1_labels, n_clusters