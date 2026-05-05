import numpy as np
import pandas as pd
import os
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, f1_score, roc_auc_score

import yaml 
import argparse
def load_data():
    """Load adjacency, times, and true cluster labels."""
    dyn_adj = np.load(FILE_ADJ)                      # (T, M, M)
    times = np.load(FILE_TIMES)                      # (T,)
    train_times = np.load(FILE_TRAIN_TIMES)          # (T_train,)
    test_times  = np.load(FILE_TEST_TIMES)           # (T_test,)
    labels_out_true = np.load(FILE_LABELS_OUT_TRUE)  # (M,)
    labels_in_true  = np.load(FILE_LABELS_IN_TRUE)   # (M,)
    return dyn_adj, times, train_times, test_times, labels_out_true, labels_in_true


def times_to_indices(all_times, subset_times, tol=1e-10):
    all_times = np.asarray(all_times)
    subset_times = np.asarray(subset_times)

    idx = []
    for t in subset_times:
        j = np.argmin(np.abs(all_times - t))
        if np.abs(all_times[j] - t) > tol:
            raise ValueError(f"Could not match time {t} to all_times (closest diff={np.abs(all_times[j]-t)})")
        idx.append(j)
    idx = np.array(sorted(set(idx)), dtype=int)
    return idx


def load_config():
    parser = argparse.ArgumentParser(
        description="Simulate, fit, and evaluate dynamic directed network embeddings."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML config file specifying all arguments."
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # optional: tiny sanity checks here
    return cfg


cfg = load_config()
#Getting true values from simulation setup

# Number of sender / receiver clusters in the TRUE model
L_OUT = cfg.get('L_out',None)   # e.g. number of sending clusters
Q_IN = cfg.get('Q_in', None)    # e.g. number of receiving clusters

FILE_ADJ = cfg.get('adj_file',None)
FILE_LABELS_OUT_TRUE = 'simulated_sender_clusters_S3.npy'
FILE_LABELS_IN_TRUE = "simulated_receiver_clusters_S3.npy"
FILE_TIMES =  "simulated_time_points_S3.npy"
FILE_TRAIN_TIMES = "simulated_train_time_points_S3.npy"       
FILE_TEST_TIMES  =  "simulated_test_time_points_S3.npy"

# For each method, specify sender and receiver embedding files
METHOD_FILES = {
    "FENDER": {
        "send":"estimated_alpha_time_S3.npy",
        "recv":"estimated_beta_time_S3.npy",
    },
    "LINE": {
        "send": "LINE_emb_S3_head.npy",
        "recv": "LINE_emb_S3_tail.npy",
    },
    "DeepWalk": {
        "send": "Deepwalk_emb_S3.npy",
        "recv": "Deepwalk_emb_S3.npy",
    },
    "Dynnode2vec": {
        "send": "Dynnode2vec_emb_S3.npy",
        "recv": "Dynnode2vec_emb_S3.npy",
    },
}


# =========================
# HELPER FUNCTIONS
# =========================


def embeddings_to_scores(emb_send, emb_recv):
    """
    Convert sender/receiver embeddings to edge scores via bilinear form.

    emb_send: (T, M, d)
    emb_recv: (T, M, d)

    Returns:
        scores: (T, M, M) where scores[t, i, j] = <alpha_i(t), beta_j(t)>
    """
    T, M, d = emb_send.shape
    scores = np.empty((T, M, M), dtype=float)
    for t in range(T):
        A = emb_send[t]        # (M, d)
        B = emb_recv[t]        # (M, d)
        scores[t] = A @ B.T    # (M, M)
    return scores


def compute_f1(y_true, scores):
    """
    Compute F1 for edge vs non-edge prediction.

    Strategy:
    - Use all off-diagonal pairs across time.
    - Choose a threshold such that the number of predicted positives
      matches the number of true edges (density-matched threshold).
    """
    T, M, _ = y_true.shape

    mask = np.ones((T, M, M), dtype=bool)
    idx = np.arange(M)
    mask[:, idx, idx] = False  # remove self loops

    y_flat = y_true[mask].ravel()
    s_flat = scores[mask].ravel()

    # Need both classes
    if y_flat.min() == y_flat.max():
        return np.nan

    # density-matched threshold: predict the same number of edges as true
    n_pos = int(y_flat.sum())
    if n_pos == 0:
        return np.nan

    order = np.argsort(-s_flat)  # descending scores
    threshold_index = n_pos - 1
    thresh = s_flat[order[threshold_index]]

    y_pred = (s_flat >= thresh).astype(int)

    return f1_score(y_flat, y_pred)


def compute_auc(y_true, scores):
    """
    Compute AUC for completeness (not used in your LaTeX table but good to check).
    """
    T, M, _ = y_true.shape

    mask = np.ones((T, M, M), dtype=bool)
    idx = np.arange(M)
    mask[:, idx, idx] = False

    y_flat = y_true[mask].ravel()
    s_flat = scores[mask].ravel()

    if y_flat.min() == y_flat.max():
        return np.nan

    return roc_auc_score(y_flat, s_flat)


def cluster_embeddings(emb, n_clusters, random_state=0):
    """
    Cluster node embeddings into n_clusters using time-averaged embeddings.

    emb: (T, M, d) → average over time → (M, d)
    Returns:
        labels_pred: (M,) cluster assignments 0..n_clusters-1
    """
    T, M, d = emb.shape
    emb_mean = emb.mean(axis=0)  # (M, d)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels_pred = km.fit_predict(emb_mean)
    return labels_pred


def compute_nmi(true_labels, pred_labels):
    """
    Normalized mutual information between true and predicted clusters.
    """
    return normalized_mutual_info_score(true_labels, pred_labels)


def prepare_test_embeddings(method_name, emb_send, emb_recv, T_total, train_idx, test_idx):
    """
    Return (emb_send_test, emb_recv_test) with shape (T_test, M, d).

    Policy:
      - FENDER: use embeddings evaluated at each test time (slice by test_idx).
      - Other methods: use the most recent training embedding and repeat it across all test times.
    """
    T_test = len(test_idx)

    # Normalize shapes:
    # allow (M,d) -> treat as single snapshot
    if emb_send.ndim == 2:
        emb_send = emb_send[None, ...]
    if emb_recv.ndim == 2:
        emb_recv = emb_recv[None, ...]

    if method_name == "FENDER":
        # Expect embeddings available on the full time grid (T_total, M, d)
        if emb_send.shape[0] != T_total or emb_recv.shape[0] != T_total:
            raise ValueError("FENDER embeddings must have T_total snapshots to evaluate at test times.")
        return emb_send[test_idx], emb_recv[test_idx]

    # Non-interval baselines: use most recent training representation
    t_last_train = int(train_idx.max())

    if emb_send.shape[0] == T_total:
        A_last = emb_send[t_last_train]
        B_last = emb_recv[t_last_train]
    else:
        # If method only produced embeddings for training snapshots, use its last available snapshot
        A_last = emb_send[-1]
        B_last = emb_recv[-1]

    emb_send_test = np.repeat(A_last[None, :, :], T_test, axis=0)
    emb_recv_test = np.repeat(B_last[None, :, :], T_test, axis=0)
    return emb_send_test, emb_recv_test
# =========================
# MAIN ANALYSIS
def main():
    dyn_adj, times, train_times, test_times, labels_out_true, labels_in_true = load_data()
    T, M, _ = dyn_adj.shape

    train_idx = times_to_indices(times, train_times)
    test_idx  = times_to_indices(times, test_times)

    Y_test = dyn_adj[test_idx]   # (T_test, M, M)
    print(f"Loaded dyn_adj with shape (T={T}, M={M}, M).")
    records = []
    


    for method_name, files in METHOD_FILES.items():
        print(f"\n=== Method: {method_name} ===")
        emb_send = np.load(files["send"])
        emb_recv = np.load(files["recv"])

        # Build test-time embeddings according to policy
        emb_send_test, emb_recv_test = prepare_test_embeddings(
            method_name, emb_send, emb_recv, T_total=T, train_idx=train_idx, test_idx=test_idx
        )

        scores_test = embeddings_to_scores(emb_send_test, emb_recv_test)

        # Evaluate link prediction ONLY on test times
        f1_val  = compute_f1(Y_test, scores_test)
        auc_val = compute_auc(Y_test, scores_test)

        if method_name == "FENDER":
            nmi_out = compute_nmi(labels_out_true, np.load('estimated_sender_clusters_S3.npy'))
            nmi_in = compute_nmi(labels_in_true, np.load('estimated_receiver_clusters_S3.npy'))
        else:
            labels_out_pred = cluster_embeddings(emb_send, L_OUT)
            labels_in_pred = cluster_embeddings(emb_recv, Q_IN)
            nmi_out = compute_nmi(labels_out_true, labels_out_pred)
            nmi_in = compute_nmi(labels_in_true, labels_in_pred)


        print(f"F1 = {f1_val:.3f}, AUC = {auc_val:.3f}, "
              f"NMI out = {nmi_out:.3f}, NMI in = {nmi_in:.3f}")

        records.append({
            "Method": method_name,
            "F1": f1_val,
            "AUC": auc_val,
            "NMI_out": nmi_out,
            "NMI_in": nmi_in,
        })

    df = pd.DataFrame.from_records(records)
    print("\nSummary (single run):")
    print(df.to_string(index=False))

        # --- NEW: attach scenario + replication and append to CSV ---
    scenario = os.environ.get("SCENARIO", "S3")
    rep = int(os.environ.get("REP", "1"))

    df["scenario"] = scenario
    df["rep"] = rep

    os.makedirs("results", exist_ok=True)
    out_csv = os.path.join("results", f"results_{scenario}.csv")

    write_header = not os.path.exists(out_csv)
    df.to_csv(out_csv, mode="a", header=write_header, index=False)

if __name__ == "__main__":
    main()
