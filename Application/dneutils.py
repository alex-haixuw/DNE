import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

def compute_auc_over_time(Y, scores, mask=None, mask_diagonal=True):
    """
    Compute ROC AUC separately for each time slice t of a dynamic network.

    Parameters
    ----------
    Y : ndarray, shape (T, N, N)
        Binary adjacency (0/1) over time.
    scores : ndarray, shape (T, N, N)
        Model scores for edges. Can be logits or probabilities; higher = more likely edge.
    mask : ndarray of bool, shape (T, N, N), optional
        If provided, only entries with mask[t, i, j] == True are used in AUC at time t.
        Useful for train/test splits or sub-sampling negatives.
    mask_diagonal : bool, default True
        If True, ignore self-loops (i == j) when computing AUC.

    Returns
    -------
    auc_per_t : ndarray, shape (T,)
        AUC at each time t. np.nan if that time slice has only one class (all 0s or all 1s)
        after masking.
    n_pairs_per_t : ndarray, shape (T,)
        Number of evaluated (i, j) pairs at each time slice.
    """
    Y = np.asarray(Y)
    scores = np.asarray(scores)
    T, N, N2 = Y.shape
    assert scores.shape == Y.shape
    assert N == N2, "Y must be (T, N, N)"

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        assert mask.shape == Y.shape

    auc_per_t = np.full(T, np.nan, dtype=float)
    n_pairs_per_t = np.zeros(T, dtype=int)

    for t in range(T):
        y_t = Y[t]
        s_t = scores[t]


        valid = np.ones((N, N), dtype=bool)


        if mask_diagonal:
            np.fill_diagonal(valid, False)


        if mask is not None:
            valid &= mask[t]


        valid &= np.isfinite(s_t)

        if not np.any(valid):

            continue

        y_flat = y_t[valid].ravel()
        s_flat = s_t[valid].ravel()


        if y_flat.min() == y_flat.max():

            n_pairs_per_t[t] = y_flat.size
            continue

        auc_per_t[t] = roc_auc_score(y_flat, s_flat)
        n_pairs_per_t[t] = y_flat.size

    return auc_per_t, n_pairs_per_t


def summarize_auc_over_time(auc_per_t, n_pairs_per_t=None):
    """
    Simple summary of time-varying AUC.

    Parameters
    ----------
    auc_per_t : ndarray, shape (T,)
        Output from compute_auc_over_time.
    n_pairs_per_t : ndarray, shape (T,), optional
        Number of evaluated pairs per t, used for weighted average.

    Returns
    -------
    summary : dict
        {
          'mean_auc': ... (nanmean over time),
          'weighted_mean_auc': ... (if counts provided),
          'min_auc': ...,
          'max_auc': ...,
        }
    """
    auc_per_t = np.asarray(auc_per_t, dtype=float)
    valid = np.isfinite(auc_per_t)

    summary = {
        "mean_auc": float(np.nanmean(auc_per_t)) if np.any(valid) else np.nan,
        "min_auc": float(np.nanmin(auc_per_t)) if np.any(valid) else np.nan,
        "max_auc": float(np.nanmax(auc_per_t)) if np.any(valid) else np.nan,
        "weighted_mean_auc": np.nan,
    }

    if n_pairs_per_t is not None:
        n_pairs_per_t = np.asarray(n_pairs_per_t, dtype=float)
        weights = np.where(valid, n_pairs_per_t, 0.0)
        if weights.sum() > 0:
            summary["weighted_mean_auc"] = float(
                np.nansum(auc_per_t * weights) / weights.sum()
            )

    return summary, auc_per_t


def _compute_auc_flat(y_true, y_score):
    """
    Compute ROC AUC from flat arrays. Uses sklearn if available,
    otherwise a rank-based implementation.
    """

    mask = np.isfinite(y_score)
    y_true = y_true[mask]
    y_score = y_score[mask]


    if y_true.size == 0 or np.all(y_true == y_true[0]):
        return np.nan

    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except Exception:

        n = y_true.size
        order = np.argsort(y_score)
        ranks = np.empty(n, dtype=float)

        ranks[order] = np.arange(1, n + 1)

        pos = (y_true == 1)
        n_pos = pos.sum()
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return np.nan

        sum_ranks_pos = ranks[pos].sum()
        auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        return float(auc)


def compute_auc_over_tensor(Y, logits, self_loops):
    """
    Compute ROC AUC over (T, N, N) tensors.
    Masks self-loops if self_loops=False.
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)
    assert Y.shape == logits.shape

    T, N, _ = Y.shape
    mask = np.ones_like(Y, dtype=bool)

    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False

    y_true = Y[mask].ravel()
    y_score = logits[mask].ravel()

    return _compute_auc_flat(y_true, y_score)


def compute_cluster_metrics(z_true, z_est):
    """
    z_true, z_est: 1D arrays of length N with integer cluster labels.
    Returns ARI, NMI, and misclassification rate (after Hungarian matching).
    """
    z_true = np.asarray(z_true, dtype=int)
    z_est = np.asarray(z_est, dtype=int)


    ari = adjusted_rand_score(z_true, z_est)
    nmi = normalized_mutual_info_score(z_true, z_est)


    K_true = z_true.max() + 1
    K_est = z_est.max() + 1


    cost = np.zeros((K_true, K_est), dtype=float)
    for i in range(K_true):
        for j in range(K_est):
            cost[i, j] = -np.sum((z_true == i) & (z_est == j))

    row_ind, col_ind = linear_sum_assignment(cost)


    mapping = {col: row for row, col in zip(col_ind, row_ind)}
    z_est_aligned = np.copy(z_est)
    for est_lab, true_lab in mapping.items():
        z_est_aligned[z_est == est_lab] = true_lab

    mis_rate = 1.0 - np.mean(z_est == z_true)

    return {
        "ARI": float(ari),
        "NMI": float(nmi),
        "mis_rate": float(mis_rate),
    }


def compute_function_ise(traj_true, traj_hat, time_weights=None):
    """
    traj_true, traj_hat: arrays of shape (T, N, R).
    time_weights: optional length-T weights; if None, uniform.

    Returns:
        ise_per_node: array (N,) with ISE for each node
        ise_mean: scalar, mean ISE over nodes
    """
    traj_true = np.asarray(traj_true, dtype=float)
    traj_hat = np.asarray(traj_hat, dtype=float)

    assert traj_true.shape == traj_hat.shape
    T, N, R = traj_true.shape

    diff = traj_true - traj_hat                    
    sq = np.sum(diff**2, axis=2)                

    if time_weights is None:
        w = np.ones(T, dtype=float) / max(T, 1)
    else:
        w = np.asarray(time_weights, dtype=float)
        w = w / (w.sum() + 1e-12)


    ise_per_node = np.sum(sq * w[:, None], axis=0)        
    ise_mean = float(ise_per_node.mean())

    return ise_per_node, ise_mean


def compute_auc_pr(y_true, y_score):
    """
    Compute Area Under Precision-Recall Curve (AUC-PR / Average Precision).

    Better than ROC-AUC for imbalanced/sparse networks because it focuses on
    the positive class (edges) and is not inflated by true negatives.

    Parameters
    ----------
    y_true : array-like
        Binary labels (0/1)
    y_score : array-like
        Predicted scores (higher = more likely edge)

    Returns
    -------
    float : AUC-PR score (0 to 1, higher is better)
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    mask = np.isfinite(y_score)
    y_true = y_true[mask]
    y_score = y_score[mask]

    if y_true.size == 0 or np.all(y_true == y_true[0]):
        return np.nan

    return float(average_precision_score(y_true, y_score))


def compute_auc_pr_tensor(Y, logits, self_loops=False):
    """
    Compute AUC-PR over (T, N, N) tensor.

    Parameters
    ----------
    Y : ndarray (T, N, N)
        Binary adjacency
    logits : ndarray (T, N, N)
        Model scores
    self_loops : bool
        Include diagonal entries

    Returns
    -------
    float : AUC-PR score
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)
    assert Y.shape == logits.shape

    T, N, _ = Y.shape
    mask = np.ones_like(Y, dtype=bool)

    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False

    y_true = Y[mask].ravel()
    y_score = logits[mask].ravel()

    return compute_auc_pr(y_true, y_score)


def compute_negative_sampled_auc(Y, logits, self_loops=False, neg_ratio=1.0, seed=None):
    """
    Compute ROC-AUC with negative sampling to balance classes.

    For sparse networks, samples neg_ratio * num_positives negatives instead
    of using all negatives. This gives a more realistic evaluation of how
    well the model ranks positives vs a manageable set of negatives.

    Parameters
    ----------
    Y : ndarray (T, N, N)
        Binary adjacency
    logits : ndarray (T, N, N)
        Model scores
    self_loops : bool
        Include diagonal entries
    neg_ratio : float
        Ratio of negatives to positives to sample (e.g., 1.0 = equal)
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    float : Negative-sampled AUC
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)

    T, N, _ = Y.shape
    mask = np.ones_like(Y, dtype=bool)

    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False

    y_true = Y[mask].ravel()
    y_score = logits[mask].ravel()


    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    n_pos = len(pos_idx)
    n_neg_sample = int(n_pos * neg_ratio)

    if n_pos == 0 or len(neg_idx) == 0:
        return np.nan


    rng = np.random.default_rng(seed)
    if n_neg_sample < len(neg_idx):
        sampled_neg_idx = rng.choice(neg_idx, size=n_neg_sample, replace=False)
    else:
        sampled_neg_idx = neg_idx


    selected_idx = np.concatenate([pos_idx, sampled_neg_idx])
    y_true_sampled = y_true[selected_idx]
    y_score_sampled = y_score[selected_idx]

    return _compute_auc_flat(y_true_sampled, y_score_sampled)


def compute_hits_at_k(Y, logits, k_values=[10, 50, 100], self_loops=False):
    """
    Compute Hits@K for link prediction.

    For each true edge, check if it appears in the top-K predictions.
    This metric is commonly used in knowledge graph completion and
    is meaningful for sparse networks.

    Parameters
    ----------
    Y : ndarray (T, N, N)
        Binary adjacency
    logits : ndarray (T, N, N)
        Model scores
    k_values : list of int
        K values to compute Hits@K for
    self_loops : bool
        Include diagonal entries

    Returns
    -------
    dict : {k: hits@k value} for each k
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)

    T, N, _ = Y.shape
    mask = np.ones_like(Y, dtype=bool)

    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False

    y_true = Y[mask].ravel()
    y_score = logits[mask].ravel()

    pos_idx = np.where(y_true == 1)[0]
    n_pos = len(pos_idx)

    if n_pos == 0:
        return {k: np.nan for k in k_values}


    order = np.argsort(-y_score)              
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))


    pos_ranks = ranks[pos_idx]

    results = {}
    for k in k_values:
        hits = np.sum(pos_ranks < k)
        results[k] = float(hits / n_pos)

    return results


def compute_mrr(Y, logits, self_loops=False):
    """
    Compute Mean Reciprocal Rank (MRR) for link prediction.

    For each true edge, compute 1/rank and average. This metric
    emphasizes how highly the model ranks true edges.

    Parameters
    ----------
    Y : ndarray (T, N, N)
        Binary adjacency
    logits : ndarray (T, N, N)
        Model scores
    self_loops : bool
        Include diagonal entries

    Returns
    -------
    float : MRR score (0 to 1, higher is better)
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)

    T, N, _ = Y.shape
    mask = np.ones_like(Y, dtype=bool)

    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False

    y_true = Y[mask].ravel()
    y_score = logits[mask].ravel()

    pos_idx = np.where(y_true == 1)[0]
    n_pos = len(pos_idx)

    if n_pos == 0:
        return np.nan


    order = np.argsort(-y_score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)             

    pos_ranks = ranks[pos_idx]
    reciprocal_ranks = 1.0 / pos_ranks

    return float(np.mean(reciprocal_ranks))


def compute_all_link_metrics(Y, logits, self_loops=False, neg_ratio=1.0, seed=42):
    """
    Compute comprehensive link prediction metrics.

    Returns a dictionary with:
    - auc_roc: Standard ROC-AUC
    - auc_pr: Precision-Recall AUC (better for sparse networks)
    - auc_neg_sampled: AUC with balanced negative sampling
    - mrr: Mean Reciprocal Rank
    - hits@10, hits@50, hits@100: Hits at K metrics
    - density: Network density (for reference)

    Parameters
    ----------
    Y : ndarray (T, N, N)
        Binary adjacency
    logits : ndarray (T, N, N)
        Model scores
    self_loops : bool
        Include diagonal
    neg_ratio : float
        Negative sampling ratio for balanced AUC
    seed : int
        Random seed

    Returns
    -------
    dict : All computed metrics
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)

    T, N, _ = Y.shape


    mask = np.ones_like(Y, dtype=bool)
    if not self_loops:
        idx = np.arange(N)
        mask[:, idx, idx] = False
    density = Y[mask].mean()

    results = {
        "density": float(density),
        "auc_roc": compute_auc_over_tensor(Y, logits, self_loops),
        "auc_pr": compute_auc_pr_tensor(Y, logits, self_loops),
        "auc_neg_sampled_1x": compute_negative_sampled_auc(Y, logits, self_loops, neg_ratio=1.0, seed=seed),
        "auc_neg_sampled_5x": compute_negative_sampled_auc(Y, logits, self_loops, neg_ratio=5.0, seed=seed),
        "mrr": compute_mrr(Y, logits, self_loops),
    }

    hits = compute_hits_at_k(Y, logits, k_values=[10, 50, 100, 500], self_loops=self_loops)
    for k, v in hits.items():
        results[f"hits@{k}"] = v

    return results


def compute_metrics_per_time(Y, logits, self_loops=False):
    """
    Compute metrics separately for each time step.

    Useful for understanding temporal performance variation.

    Returns
    -------
    dict of lists : Each metric as a list over time
    """
    Y = np.asarray(Y)
    logits = np.asarray(logits)
    T = Y.shape[0]

    metrics_per_t = {
        "auc_roc": [],
        "auc_pr": [],
        "density": [],
    }

    for t in range(T):
        Y_t = Y[t:t+1]                 
        logits_t = logits[t:t+1]

        N = Y_t.shape[1]
        mask = np.ones_like(Y_t, dtype=bool)
        if not self_loops:
            idx = np.arange(N)
            mask[:, idx, idx] = False

        density = Y_t[mask].mean()
        auc_roc = compute_auc_over_tensor(Y_t, logits_t, self_loops)
        auc_pr = compute_auc_pr_tensor(Y_t, logits_t, self_loops)

        metrics_per_t["density"].append(float(density))
        metrics_per_t["auc_roc"].append(float(auc_roc))
        metrics_per_t["auc_pr"].append(float(auc_pr))

    return metrics_per_t


