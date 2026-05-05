import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def plot_activity_heatmap(A, mode="total", log1p=True, sort_by="total",
                          day_labels=None, ant_labels=None,
                          figsize=(10, 8), title=None):
    """
    Heatmap of per-ant activity over time from dynamic adjacency matrices.

    Parameters
    ----------
    A : np.ndarray
        Dynamic adjacency tensor of shape (T, M, M). Can be binary or weighted.
        A[t, i, j] is the directed edge i -> j at time t.
    mode : {"out", "in", "total"}
        Activity definition per ant per time:
          - "out": out-degree/strength = sum_j A[t, i, j]
          - "in" : in-degree/strength  = sum_i A[t, i, j]
          - "total": in + out
    log1p : bool
        If True, apply log(1 + activity) for visualization (helps heavy tails).
    sort_by : {"out", "in", "total", None}
        How to sort ants (rows) for visual clarity:
          - "out"/"in"/"total": sort by time-aggregated activity in that mode
          - None: no sorting
    day_labels : list[str] or None
        Optional labels for x-axis ticks (length T). If None, uses 0..T-1.
    ant_labels : list[str] or None
        Optional labels for y-axis ticks (length M). If None, uses 0..M-1.
    figsize : tuple
        Figure size.
    title : str or None
        Title override.

    Returns
    -------
    activity : np.ndarray
        Activity matrix of shape (M, T) after sorting (if applied).
    order : np.ndarray
        The row order used (indices into original ants).
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError("A must have shape (T, M, M)")

    T, M, _ = A.shape


    out_act = A.sum(axis=2)                  
    in_act  = A.sum(axis=1)                  

    if mode == "out":
        act = out_act
    elif mode == "in":
        act = in_act
    elif mode == "total":
        act = out_act + in_act
    else:
        raise ValueError("mode must be one of {'out','in','total'}")


    act = act.T          


    act_plot = np.log1p(act) if log1p else act


    order = np.arange(M)
    if sort_by is not None:
        if sort_by == "out":
            score = out_act.sum(axis=0)        
        elif sort_by == "in":
            score = in_act.sum(axis=0)
        elif sort_by == "total":
            score = (out_act + in_act).sum(axis=0)
        else:
            raise ValueError("sort_by must be one of {'out','in','total',None}")
        order = np.argsort(-score)              
        act_plot = act_plot[order]
        act = act[order]
    return act, order,act_plot


def _edge_index_map(M: int):
    """
    Build helpers to vectorize edges excluding diagonal.
    Returns:
      keep_mask: boolean mask over M*M entries where i!=j
      ij_from_flat: function to map flat index -> (i,j)
    """
    keep_mask = np.ones(M * M, dtype=bool)
    diag = np.arange(M) * (M + 1)
    keep_mask[diag] = False

    def ij_from_flat(idx):
        i = idx // M
        j = idx % M
        return int(i), int(j)

    return keep_mask, ij_from_flat


def edge_sets_from_adjacency(A, top_k=None, threshold=1e-12):
    """
    Convert dynamic adjacency tensor A (T,M,M) into boolean edge-indicator matrix E (T, M*(M-1))
    excluding diagonal.

    If top_k is None:
      - For binary A: treat A>0 as edges.
      - For weighted A: treat A>threshold as edges.
    If top_k is int:
      - Keep only the top_k strongest edges per time (by A[t,i,j]) excluding diagonal.

    Returns:
      E: boolean array shape (T, P) where P = M*(M-1)
      weights_vec: float array shape (T, P) of vectorized weights (excluding diagonal)
    """
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError("A must have shape (T, M, M)")

    T, M, _ = A.shape
    keep_mask, _ = _edge_index_map(M)


    W_full = A.reshape(T, M * M)
    W = W_full[:, keep_mask]                     

    if top_k is None:
        E = W > threshold
    else:
        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError("top_k must be positive or None")
        P = W.shape[1]
        k = min(top_k, P)
        E = np.zeros((T, P), dtype=bool)


        for t in range(T):
            idx = np.argpartition(W[t], -k)[-k:]

            idx = idx[W[t, idx] > threshold]
            E[t, idx] = True

    return E, W


def jaccard_matrix(E):
    """
    Compute T x T Jaccard similarity matrix between edge sets.

    E: boolean array (T, P) where P = number of possible directed edges excluding self-loops.
    Returns: J (T, T)
    """
    E = np.asarray(E, dtype=bool)
    T, P = E.shape
    J = np.zeros((T, T), dtype=float)


    sizes = E.sum(axis=1).astype(float)        

    for t in range(T):
        Et = E[t]
        for s in range(t, T):
            inter = np.logical_and(Et, E[s]).sum()
            union = sizes[t] + sizes[s] - inter
            Jts = (inter / union) if union > 0 else 1.0
            J[t, s] = Jts
            J[s, t] = Jts
    return J


def edge_persistence_curve(E, max_lag=None, normalize_by="Et"):
    """
    Compute edge persistence as a function of lag Δ.

    persist(Δ) = average over t of |E_t ∩ E_{t+Δ}| / denom

    normalize_by:
      - "Et"  : denom = |E_t|   (fraction of edges at t that persist Δ steps)
      - "union": denom = |E_t ∪ E_{t+Δ}| (Jaccard at lag Δ averaged over t)
      - "min" : denom = min(|E_t|, |E_{t+Δ}|)

    Returns:
      lags: array [1..max_lag]
      persist: array of same length
    """
    E = np.asarray(E, dtype=bool)
    T, P = E.shape
    if max_lag is None:
        max_lag = T - 1
    max_lag = min(int(max_lag), T - 1)

    sizes = E.sum(axis=1).astype(float)
    lags = np.arange(1, max_lag + 1)
    out = np.zeros_like(lags, dtype=float)

    for idx, d in enumerate(lags):
        vals = []
        for t in range(T - d):
            inter = np.logical_and(E[t], E[t + d]).sum()
            if normalize_by == "Et":
                denom = sizes[t]
            elif normalize_by == "union":
                denom = sizes[t] + sizes[t + d] - inter
            elif normalize_by == "min":
                denom = min(sizes[t], sizes[t + d])
            else:
                raise ValueError("normalize_by must be one of {'Et','union','min'}")
            vals.append(inter / denom if denom > 0 else 0.0)
        out[idx] = float(np.mean(vals)) if vals else np.nan
    return lags, out


def top_edges_table(A, t, top_k=20, threshold=1e-12, directed=True):
    """
    Return top_k edges (i->j) by weight on day t.
    Useful for a simple descriptive table (who interacts with whom).

    A: (T,M,M)
    Returns list of tuples: (i, j, weight)
    """
    T, M, _ = A.shape
    if not (0 <= t < T):
        raise ValueError("t out of range")

    keep_mask, ij_from_flat = _edge_index_map(M)
    w_full = A[t].reshape(M * M)
    w = w_full[keep_mask]

    if not directed:
        A_sym = np.maximum(A[t], A[t].T)
        w_full = A_sym.reshape(M * M)
        w = w_full[keep_mask]

    k = min(int(top_k), w.size)
    idx = np.argpartition(w, -k)[-k:]
    idx = idx[w[idx] > threshold]

    idx = idx[np.argsort(-w[idx])]

    edges = []


    full_indices = np.flatnonzero(keep_mask)        
    for compressed_idx in idx[:top_k]:
        full_flat = full_indices[compressed_idx]
        i, j = ij_from_flat(full_flat)
        edges.append((i, j, float(w[compressed_idx])))
    return edges


def plot_jaccard_heatmap(J, title="Edge-set Jaccard similarity over time"):
    plt.figure(figsize=(7, 6))
    im = plt.imshow(J, aspect="auto", interpolation="nearest")
    plt.colorbar(im, label="Jaccard similarity")
    plt.xlabel("Day index")
    plt.ylabel("Day index")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_persistence_curve(lags, persist, title="Edge persistence vs lag"):
    plt.figure(figsize=(7, 4))
    plt.plot(lags, persist, marker="o")
    plt.xlabel("Lag Δ (days)")
    plt.ylabel("Persistence")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def build_aggregate_undirected(A, agg="sum"):
    """
    A: (T, M, M) numpy array
    Returns an undirected weighted matrix W (M, M) used only for layout.
    """
    if agg == "sum":
        S = A.sum(axis=0)
    elif agg == "mean":
        S = A.mean(axis=0)
    elif agg == "max":
        S = A.max(axis=0)
    else:
        raise ValueError("agg must be one of {'sum','mean','max'}")


    W = S + S.T
    np.fill_diagonal(W, 0.0)
    return W

def threshold_edges(W, method="topk", topk=3, q=0.99):
    """
    Keep a sparse set of edges for visualization.
    method:
      - 'topk': keep topk outgoing edges per node (on W)
      - 'quantile': keep edges above quantile q
    Returns a boolean mask (M,M) of edges to keep.
    """
    M = W.shape[0]
    keep = np.zeros((M, M), dtype=bool)
    if method == "topk":
        for i in range(M):
            row = W[i].copy()
            row[i] = -np.inf

            idx = np.argpartition(row, -topk)[-topk:]
            for j in idx:
                if np.isfinite(row[j]) and row[j] > 0:
                    keep[i, j] = True
    elif method == "quantile":
        thr = np.quantile(W[W > 0], q) if np.any(W > 0) else np.inf
        keep = (W >= thr)
        np.fill_diagonal(keep, False)
    else:
        raise ValueError("method must be 'topk' or 'quantile'")
    return keep

def plot_snapshots_small_multiples(A, days=None, ncols=3,
                                  layout_agg="sum",
                                  edge_keep_method="topk",
                                  edge_topk=3,
                                  edge_quantile=0.99,
                                  directed=True,
                                  node_size=60,
                                  figsize=(12, 8),
                                  title_prefix="Day"):
    """
    A: (T,M,M)
    days: list of day indices to plot; if None pick evenly spaced 6 days
    directed: draw arrows if True
    """
    T, M, _ = A.shape
    if days is None:

        k = min(6, T)
        days = np.linspace(0, T-1, k, dtype=int).tolist()


    W_layout = build_aggregate_undirected(A, agg=layout_agg)
    G_layout = nx.from_numpy_array(W_layout)              
    pos = nx.spring_layout(G_layout, seed=0)                   

    nplots = len(days)
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    for ax in axes.ravel():
        ax.axis("off")

    for idx_plot, t in enumerate(days):
        ax = axes.ravel()[idx_plot]
        At = A[t].copy()
        np.fill_diagonal(At, 0)


        W_vis = At + At.T
        if edge_keep_method == "topk":
            keep = threshold_edges(W_vis, method="topk", topk=edge_topk)
        else:
            keep = threshold_edges(W_vis, method="quantile", q=edge_quantile)


        if directed:
            G = nx.DiGraph()
            G.add_nodes_from(range(M))


            ii, jj = np.where(keep)
            for i, j in zip(ii, jj):
                if At[i, j] > 0:
                    G.add_edge(i, j, weight=float(At[i, j]))
        else:
            G = nx.Graph()
            G.add_nodes_from(range(M))
            ii, jj = np.where(np.triu(keep, 1))
            for i, j in zip(ii, jj):
                w = float(W_vis[i, j])
                if w > 0:
                    G.add_edge(i, j, weight=w)

        ax.set_title(f"{title_prefix} {t+1}", weight='bold')


        nx.draw_networkx_nodes(G, pos, node_size=node_size, ax=ax)


        edges = list(G.edges())
        if edges:
            weights = np.array([G[u][v].get("weight", 1.0) for u, v in edges], dtype=float)

            w = 1.0 + 2.0 * (weights - weights.min()) / (np.ptp(weights) + 1e-12)

            nx.draw_networkx_edges(
                G, pos, ax=ax,
                arrows=directed,
                width=w
            )

    plt.tight_layout()
    return fig


import numpy as np
import networkx as nx

from networkx.algorithms.community.quality import modularity

def build_similarity(At, mode="A2"):
    At = At.astype(float).copy()
    np.fill_diagonal(At, 0.0)

    if mode == "A2":
        S = At @ At                                                              

        S = S + S.T

    elif mode == "AAt":                                                     
        S = At @ At.T

    elif mode == "AtA":                                                    
        S = At.T @ At

    elif mode == "sym_square":                         
        W = At + At.T
        S = W @ W

    else:
        raise ValueError("mode must be one of: A2, AAt, AtA, sym_square")

    np.fill_diagonal(S, 0.0)
    return S

def sparsify_topk(S, topk=10):
    """Keep top-k edges per node in symmetric matrix S."""
    M = S.shape[0]
    keep = np.zeros((M, M), dtype=bool)
    for i in range(M):
        row = S[i].copy()
        row[i] = -np.inf
        if topk < M:
            idx = np.argpartition(row, -topk)[-topk:]
        else:
            idx = np.arange(M)
        for j in idx:
            if np.isfinite(row[j]) and row[j] > 0:
                keep[i, j] = True
                keep[j, i] = True                    
    S2 = np.where(keep, S, 0.0)
    np.fill_diagonal(S2, 0.0)
    return S2

def louvain_communities_safe(G, seed=0):
    try:
        from networkx.algorithms.community import louvain_communities
        return louvain_communities(G, seed=seed, weight="weight")
    except Exception:
        from networkx.algorithms.community import greedy_modularity_communities
        return list(greedy_modularity_communities(G, weight="weight"))

def modularity_over_time_squared(A, mode="AAt", topk=10, seed=0):
    T, M, _ = A.shape
    Q = np.zeros(T, dtype=float)
    K = np.zeros(T, dtype=int)

    for t in range(T):
        S = build_similarity(A[t], mode=mode)
        S = sparsify_topk(S, topk=topk)

        G = nx.from_numpy_array(S)                             
        comms = louvain_communities_safe(G, seed=seed)
        K[t] = len(comms)
        Q[t] = modularity(G, comms, weight="weight")

    return Q, K


def plot_modularity(Q, K, times=None):
    T = len(Q)
    x = np.arange(T) if times is None else np.asarray(times)

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(x, Q)
    ax1.set_xlabel("Day" if times is None else "Time")
    ax1.set_ylabel("Modularity")

    ax2 = ax1.twinx()
    ax2.plot(x, K)
    ax2.set_ylabel("# communities")

    plt.tight_layout()
    return fig