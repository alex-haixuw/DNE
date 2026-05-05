import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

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

        # base mask: everything is valid
        valid = np.ones((N, N), dtype=bool)

        # drop diagonal if requested
        if mask_diagonal:
            np.fill_diagonal(valid, False)

        # apply user mask if given
        if mask is not None:
            valid &= mask[t]

        # drop NaN / inf scores if any
        valid &= np.isfinite(s_t)

        if not np.any(valid):
            # nothing to evaluate at this time
            continue

        y_flat = y_t[valid].ravel()
        s_flat = s_t[valid].ravel()

        # need at least one positive and one negative
        if y_flat.min() == y_flat.max():
            # all 0 or all 1 -> AUC undefined; leave as NaN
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
    # Drop non-finite scores
    mask = np.isfinite(y_score)
    y_true = y_true[mask]
    y_score = y_score[mask]

    # Need both classes
    if y_true.size == 0 or np.all(y_true == y_true[0]):
        return np.nan

    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        # Manual rank-based AUC
        n = y_true.size
        order = np.argsort(y_score)
        ranks = np.empty(n, dtype=float)
        # 1-based ranks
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

    # 1) Label-invariant measures
    ari = adjusted_rand_score(z_true, z_est)
    nmi = normalized_mutual_info_score(z_true, z_est)

    # 2) Misclassification rate via Hungarian alignment (optional)
    K_true = z_true.max() + 1
    K_est = z_est.max() + 1

    # cost[i,j] = negative number of points assigned to both true=i and est=j
    cost = np.zeros((K_true, K_est), dtype=float)
    for i in range(K_true):
        for j in range(K_est):
            cost[i, j] = -np.sum((z_true == i) & (z_est == j))

    row_ind, col_ind = linear_sum_assignment(cost)

    # build mapping est_label -> aligned_label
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

    diff = traj_true - traj_hat         # (T, N, R)
    sq = np.sum(diff**2, axis=2)        # (T, N)

    if time_weights is None:
        w = np.ones(T, dtype=float) / max(T, 1)
    else:
        w = np.asarray(time_weights, dtype=float)
        w = w / (w.sum() + 1e-12)

    # integrate over time: sum_t w_t * ||diff(t)||^2
    ise_per_node = np.sum(sq * w[:, None], axis=0)  # (N,)
    ise_mean = float(ise_per_node.mean())

    return ise_per_node, ise_mean


