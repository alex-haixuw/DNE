from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch


def _safe_import_local(module_name: str):
    """Import a sibling module when this script is executed from anywhere."""
    import importlib, sys
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return importlib.import_module(module_name)


dynamic_embedding_utils = _safe_import_local("dynamic_embedding_utils")
dneutils = _safe_import_local("dneutils")
LINE_mod = _safe_import_local("LINE")
DW_mod = _safe_import_local("deepwalk_dynamic")
N2V_mod = _safe_import_local("dynnode2vec_dynamic")


def load_yaml(path: Optional[str]) -> Dict:
    if not path:
        return {}
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def set_seeds(seed: int = 123):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dyn_adj(dyn_adj: np.ndarray) -> np.ndarray:
    dyn_adj = np.asarray(dyn_adj)
    if dyn_adj.ndim != 3 or dyn_adj.shape[1] != dyn_adj.shape[2]:
        raise ValueError(f"Expected dyn_adj with shape (T,M,M); got {dyn_adj.shape}")

    if dyn_adj.dtype.kind not in ("i", "u", "b"):
        dyn_adj = (dyn_adj > 0).astype(np.int8)
    return dyn_adj


def split_times(times: np.ndarray, train_portion: float, mode: str, seed: int = 123) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return integer indices for train/test split.
      - temporal: first floor(train_portion*T) times are train, rest test
      - random: sample train indices with endpoints always included (as SF_scenario1)
    """
    times = np.asarray(times).reshape(-1)
    T = len(times)
    if T <= 1:
        idx = np.arange(T, dtype=int)
        return idx, np.array([], dtype=int)

    train_portion = float(train_portion)
    train_portion = max(0.0, min(1.0, train_portion))

    if mode == "temporal":
        n_train = int(np.floor(T * train_portion))
        n_train = max(1, min(T, n_train))
        train_idx = np.arange(n_train, dtype=int)
        test_idx = np.arange(n_train, T, dtype=int)
        return train_idx, test_idx

    if mode == "random":
        rng = np.random.default_rng(seed)
        n_train = min(T, max(2, int(np.floor(T * train_portion))))
        core = np.arange(1, T - 1, dtype=int)
        n_extra = max(0, n_train - 2)
        chosen = rng.choice(core, size=n_extra, replace=False) if n_extra > 0 else np.array([], dtype=int)
        train_idx = np.sort(np.concatenate(([0, T - 1], chosen))).astype(int)
        test_idx = np.setdiff1d(np.arange(T, dtype=int), train_idx)
        return train_idx, np.sort(test_idx)

    raise ValueError("split mode must be one of: temporal, random")


def compute_auc_tensor(y_true: np.ndarray, logits: np.ndarray, self_loops: bool = False) -> float:
    """
    Use your existing AUC utility if available; fall back to sklearn otherwise.
    Expects y_true, logits shape (T, M, M).
    """
    if hasattr(dneutils, "compute_auc_over_tensor"):
        return float(dneutils.compute_auc_over_tensor(y_true, logits, self_loops=self_loops))

    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    logits = np.asarray(logits)
    if y_true.shape != logits.shape:
        raise ValueError(f"y_true/logits shape mismatch: {y_true.shape} vs {logits.shape}")

    T, M, _ = y_true.shape
    if self_loops:
        mask = np.ones_like(y_true, dtype=bool)
    else:
        mask = np.ones((T, M, M), dtype=bool)
        idx = np.arange(M)
        mask[:, idx, idx] = False
    y = y_true[mask].astype(int)
    s = logits[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def fit_proposed(
    dyn_adj: np.ndarray,
    times: np.ndarray,
    train_idx: np.ndarray,
    cfg: Dict,
    device: torch.device,
) -> Dict:
    """
    Fit DynamicBilinearModel on Y_train and return embeddings & coefficients.

    Returns a dict with:
      - Gamma_alpha, Gamma_beta: (M,R,K)
      - alpha_obs, beta_obs: (T,M,R) evaluated at observed times
    """
    Y_np = dyn_adj
    T, M, _ = Y_np.shape


    deg_alpha = int(cfg.get("deg_alpha", 3))
    knots_alpha = int(cfg.get("knots_alpha", 8))
    deg_beta = int(cfg.get("deg_beta", 3))
    knots_beta = int(cfg.get("knots_beta", 8))

    Phi_all_a = dynamic_embedding_utils.build_bspline_basis(times, degree=deg_alpha, n_internal_knots=knots_alpha)
    Phi_all_b = dynamic_embedding_utils.build_bspline_basis(times, degree=deg_beta,  n_internal_knots=knots_beta)

    Phi_train_a = torch.from_numpy(Phi_all_a[train_idx]).float().to(device)
    Phi_train_b = torch.from_numpy(Phi_all_b[train_idx]).float().to(device)


    G_alpha_np = dynamic_embedding_utils.basis_norm_gram(Phi_all_a)
    G_beta_np  = dynamic_embedding_utils.basis_norm_gram(Phi_all_b)
    R_alpha_np = dynamic_embedding_utils.basis_roughness_gram(times, Phi_all_a)
    R_beta_np  = dynamic_embedding_utils.basis_roughness_gram(times, Phi_all_b)

    G_alpha = torch.from_numpy(G_alpha_np).float().to(device)
    G_beta  = torch.from_numpy(G_beta_np ).float().to(device)
    R_alpha = torch.from_numpy(R_alpha_np).float().to(device)
    R_beta  = torch.from_numpy(R_beta_np ).float().to(device)

    K_alpha = Phi_all_a.shape[1]
    K_beta  = Phi_all_b.shape[1]

    latentD = int(cfg.get("latentD", 6))

    L_senders   = int(cfg.get("L_senders", 1))
    Q_receivers = int(cfg.get("Q_receivers", 1))

    diag_zero = bool(cfg.get("diag_zero", True))
    pos_weight = cfg.get("pos_weight", None)

    model = dynamic_embedding_utils.DynamicBilinearModel(
        num_nodes=M,
        latentD=latentD,
        K_alpha=K_alpha,
        K_beta=K_beta,
        L_senders=L_senders,
        Q_receivers=Q_receivers,
        diag_zero=diag_zero,
        pos_weight=pos_weight,
    ).to(device)
    model.set_basis_mats(G_alpha=G_alpha, G_beta=G_beta, R_alpha=R_alpha, R_beta=R_beta)


    lr_alpha = float(cfg.get("lr_alpha", 0.01))
    lr_beta  = float(cfg.get("lr_beta", 0.01))
    opt_alpha = torch.optim.AdamW([{"params": [model.Gamma_alpha]}, {"params": [model.C_alpha]}], lr=lr_alpha)
    opt_beta  = torch.optim.AdamW([{"params": [model.Gamma_beta ]}, {"params": [model.C_beta ]}], lr=lr_beta)

    with torch.no_grad():
        model.z_alpha = torch.randint(low=0, high=model.L, size=(M,), device=device)
        model.z_beta  = torch.randint(low=0, high=model.Q, size=(M,), device=device)
        model.recompute_centers()

    epochs = int(cfg.get("epochs", 1000))
    alpha_batch = int(cfg.get("alpha_batch", 10))
    beta_batch  = int(cfg.get("beta_batch", 10))
    print_every = int(cfg.get("print_every", 100))


    lam_norm_alpha    = float(cfg.get("lambda_norm_alpha", 0.0))
    lam_rough_alpha   = float(cfg.get("lambda_rough_alpha", 0.0))
    lam_cluster_alpha = float(cfg.get("lambda_cluster_alpha", 0.0))
    lam_sep_alpha     = float(cfg.get("lambda_sep_alpha", 0.0))
    alpha_sep_margin  = float(cfg.get("alpha_sep_margin", 1.0))

    lam_norm_beta    = float(cfg.get("lambda_norm_beta", 0.0))
    lam_rough_beta   = float(cfg.get("lambda_rough_beta", 0.0))
    lam_cluster_beta = float(cfg.get("lambda_cluster_beta", 0.0))
    lam_sep_beta     = float(cfg.get("lambda_sep_beta", 0.0))
    beta_sep_margin  = float(cfg.get("beta_sep_margin", 1.0))

    Y = torch.from_numpy(Y_np).to(device)
    Y_train = Y[train_idx]

    model.train()
    for ep in range(1, epochs + 1):

        opt_alpha.zero_grad(set_to_none=True)
        loss_a = model.alpha_block_loss(
            Phi_train_a, Phi_train_b, Y_train,
            batch_size=alpha_batch,
            lam_cluster_alpha=lam_cluster_alpha,
            lam_norm_alpha=lam_norm_alpha,
            lam_rough_alpha=lam_rough_alpha,
            lam_sep_alpha=lam_sep_alpha,
            sep_margin=alpha_sep_margin,
        )
        loss_a.backward()
        opt_alpha.step()


        opt_beta.zero_grad(set_to_none=True)
        loss_b = model.beta_block_loss(
            Phi_train_a, Phi_train_b, Y_train,
            batch_size=beta_batch,
            lam_cluster_beta=lam_cluster_beta,
            lam_norm_beta=lam_norm_beta,
            lam_rough_beta=lam_rough_beta,
            lam_sep_beta=lam_sep_beta,
            sep_margin=beta_sep_margin,
        )
        loss_b.backward()
        opt_beta.step()


        if (model.L > 1 or model.Q > 1) and (ep % 10 == 0):
            with torch.no_grad():
                model.recompute_centers()

        if print_every > 0 and (ep % print_every == 0 or ep == 1 or ep == epochs):
            print(f"[proposed] epoch {ep:04d}/{epochs}  loss_alpha={loss_a.item():.4f}  loss_beta={loss_b.item():.4f}")


    Phi_all_a_t = torch.from_numpy(Phi_all_a).float().to(device)
    Phi_all_b_t = torch.from_numpy(Phi_all_b).float().to(device)
    with torch.no_grad():
        alpha_all = model.compute_alpha_all(Phi_all_a_t, detach=True).cpu().numpy()           
        beta_all  = model.compute_beta_all (Phi_all_b_t, detach=True).cpu().numpy()           
        Gamma_alpha = model.Gamma_alpha.detach().cpu().numpy()           
        Gamma_beta  = model.Gamma_beta.detach().cpu().numpy()

    return {
        "Gamma_alpha": Gamma_alpha,
        "Gamma_beta": Gamma_beta,
        "alpha_obs": alpha_all,
        "beta_obs": beta_all,
    }


def run_line(dyn_adj: np.ndarray, train_idx: np.ndarray, cfg: Dict, mode: str = "last_train") -> Dict:
    """
    Train LINE on either:
      - last_train snapshot only (fast)
      - all snapshots (slow)

    Returns:
      - src_emb, dst_emb: (M,d) or (T,M,d)
    """
    emb_dim = int(cfg.get("line_latentD", 6))
    epochs = int(cfg.get("line_epochs", 5))
    neg_samples = int(cfg.get("line_neg_samples", 100))
    lr = float(cfg.get("line_lr", 0.01))
    batch_size = int(cfg.get("line_batch_size", 128))
    cpu = bool(cfg.get("line_cpu", False))
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")

    if mode == "last_train":
        t_last = int(train_idx.max())
        src, dst = LINE_mod.train_line_snapshot(
            dyn_adj[t_last],
            emb_dim,
            epochs,
            batch_size,
            neg_samples,
            lr,
            device,
        )
        return {"src_emb": src, "dst_emb": dst, "trained_on": "last_train", "t_last": t_last}

    if mode == "all":
        T, M, _ = dyn_adj.shape
        src_all = np.zeros((T, M, emb_dim), dtype=float)
        dst_all = np.zeros((T, M, emb_dim), dtype=float)
        for t in range(T):
            src, dst = LINE_mod.train_line_snapshot(
                dyn_adj[t], emb_dim, epochs, batch_size, neg_samples, lr, device
            )
            src_all[t] = src
            dst_all[t] = dst
            print(f"[LINE] trained snapshot t={t+1}/{T}")
        return {"src_emb": src_all, "dst_emb": dst_all, "trained_on": "all"}

    raise ValueError("baseline mode must be last_train or all")


def run_deepwalk(dyn_adj: np.ndarray, train_idx: np.ndarray, cfg: Dict, mode: str = "last_train") -> Dict:
    """
    DeepWalk baseline reproduced from deepwalk_dynamic.py.
    """

    import networkx as nx
    from gensim.models import Word2Vec
    import random

    emb_dim = int(cfg.get("DW_latentD", 64))
    num_walks = int(cfg.get("DW_num_walks", 10))
    walk_length = int(cfg.get("DW_walk_length", 40))
    window_size = int(cfg.get("DW_window_size", 5))
    epochs = int(cfg.get("DW_epochs", 5))
    workers = int(cfg.get("DW_workers", 1))

    def _fit_one(A: np.ndarray) -> np.ndarray:
        G = nx.from_numpy_array(A, create_using=nx.Graph)
        walks = DW_mod.generate_random_walks(G, num_walks, walk_length)                           
        model = Word2Vec(
            walks,
            vector_size=emb_dim,
            window=window_size,
            sg=1,
            workers=workers,
            min_count=0,
            epochs=epochs,
        )
        M = A.shape[0]
        emb = np.zeros((M, emb_dim), dtype=float)
        for node in range(M):
            emb[node, :] = model.wv[str(node)]
        return emb

    if mode == "last_train":
        t_last = int(train_idx.max())
        emb = _fit_one(dyn_adj[t_last])
        return {"emb": emb, "trained_on": "last_train", "t_last": t_last}

    if mode == "all":
        T, M, _ = dyn_adj.shape
        emb_all = np.zeros((T, M, emb_dim), dtype=float)
        for t in range(T):
            emb_all[t] = _fit_one(dyn_adj[t])
            print(f"[DeepWalk] trained snapshot t={t+1}/{T}")
        return {"emb": emb_all, "trained_on": "all"}

    raise ValueError("baseline mode must be last_train or all")


def run_dynnode2vec(dyn_adj: np.ndarray, train_idx: np.ndarray, cfg: Dict, mode: str = "last_train") -> Dict:
    """
    DynNode2Vec baseline reproduced from dynnode2vec_dynamic.py (incremental Word2Vec over time).
    """
    import networkx as nx
    from gensim.models import Word2Vec
    import random

    emb_dim = int(cfg.get("N2V_latentD", 6))
    num_walks = int(cfg.get("N2V_num_walks", 10))
    walk_length = int(cfg.get("N2V_walk_length", 40))
    window_size = int(cfg.get("N2V_window_size", 5))
    workers = int(cfg.get("N2V_workers", 1))
    epochs = int(cfg.get("N2V_epochs", 5))
    negative = int(cfg.get("N2V_negative", 5))                                       

    def _walks(A: np.ndarray):
        G = nx.from_numpy_array(A, create_using=nx.DiGraph)
        return N2V_mod.generate_walks(G, num_walks, walk_length)

    def _extract(model: Word2Vec, M: int) -> np.ndarray:
        emb = np.zeros((M, emb_dim), dtype=float)
        for node in range(M):
            emb[node, :] = model.wv[str(node)]
        return emb

    if mode == "last_train":
        t_last = int(train_idx.max())
        walks = _walks(dyn_adj[t_last])
        model = Word2Vec(
            sentences=walks,
            vector_size=emb_dim,
            window=window_size,
            sg=1,
            hs=0,
            negative=negative,
            min_count=0,
            workers=workers,
            epochs=epochs,
        )
        emb = _extract(model, dyn_adj.shape[1])
        return {"emb": emb, "trained_on": "last_train", "t_last": t_last}

    if mode == "all":
        T, M, _ = dyn_adj.shape
        embeddings = np.zeros((T, M, emb_dim), dtype=float)
        model = None
        for t in range(T):
            walks = _walks(dyn_adj[t])
            if model is None:
                model = Word2Vec(
                    sentences=walks,
                    vector_size=emb_dim,
                    window=window_size,
                    sg=1,
                    hs=0,
                    negative=negative,
                    min_count=0,
                    workers=workers,
                    epochs=epochs,
                )
            else:
                model.build_vocab(walks, update=True)
                model.train(walks, total_examples=len(walks), epochs=epochs)
            embeddings[t] = _extract(model, M)
            print(f"[DynNode2Vec] completed snapshot t={t+1}/{T}")
        return {"emb": embeddings, "trained_on": "all"}

    raise ValueError("baseline mode must be last_train or all")


def score_from_sender_receiver(sender: np.ndarray, receiver: np.ndarray) -> np.ndarray:
    """
    logits_ij = <sender_i, receiver_j> / sqrt(d).
    sender, receiver: (..., M, d) -> logits (..., M, M)
    """
    d = int(sender.shape[-1])
    scale = np.sqrt(max(d, 1))
    return np.einsum("...id,...jd->...ij", sender, receiver) / scale


def get_test_logits_proposed(alpha_obs: np.ndarray, beta_obs: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    return score_from_sender_receiver(alpha_obs[test_idx], beta_obs[test_idx])


def get_test_logits_line(line_out: Dict, test_idx: np.ndarray) -> np.ndarray:
    src = line_out["src_emb"]
    dst = line_out["dst_emb"]
    if src.ndim == 2:
        src_t = np.repeat(src[None, :, :], len(test_idx), axis=0)
        dst_t = np.repeat(dst[None, :, :], len(test_idx), axis=0)
    else:
        src_t = src[test_idx]
        dst_t = dst[test_idx]
    return score_from_sender_receiver(src_t, dst_t)


def get_test_logits_singleemb(emb_out: Dict, test_idx: np.ndarray) -> np.ndarray:
    emb = emb_out["emb"]
    if emb.ndim == 2:
        emb_t = np.repeat(emb[None, :, :], len(test_idx), axis=0)
    else:
        emb_t = emb[test_idx]
    return score_from_sender_receiver(emb_t, emb_t)


def parse_args():
    p = argparse.ArgumentParser(description="Run proposed + baselines on a dynamic adjacency .npy and compute AUC.")
    p.add_argument("--adj_file", type=str, required=True, help="Path to .npy file with shape (T,M,M)")
    p.add_argument("--times_file", type=str, default=None, help="Optional .npy of shape (T,) with observation times")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (hyperparams)")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory")
    p.add_argument("--split", type=str, default="temporal", choices=["temporal", "random"], help="Train/test time split mode")
    p.add_argument("--train_portion", type=float, default=0.8, help="Fraction of time points for training")
    p.add_argument("--seed", type=int, default=123, help="Random seed")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device for proposed method")
    p.add_argument("--baseline_mode", type=str, default="last_train", choices=["last_train", "all"],
                   help="Train baselines on last training snapshot (fast) or all snapshots (slow)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seeds(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dyn_adj = ensure_dyn_adj(np.load(args.adj_file))
    T, M, _ = dyn_adj.shape

    if args.times_file:
        times = np.load(args.times_file).reshape(-1)
        if len(times) != T:
            raise ValueError(f"times_file length {len(times)} does not match T={T}")
    else:
        times = np.linspace(0.0, 1.0, T)

    train_idx, test_idx = split_times(times, args.train_portion, args.split, seed=args.seed)
    print(f"Loaded dyn_adj shape {dyn_adj.shape}. Train times: {len(train_idx)}, Test times: {len(test_idx)}")


    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for proposed model: {device}")


    proposed = fit_proposed(dyn_adj, times, train_idx, cfg, device=device)
    np.save(out_dir / "proposed_Gamma_alpha.npy", proposed["Gamma_alpha"])
    np.save(out_dir / "proposed_Gamma_beta.npy", proposed["Gamma_beta"])
    np.save(out_dir / "proposed_alpha_obs.npy", proposed["alpha_obs"])
    np.save(out_dir / "proposed_beta_obs.npy", proposed["beta_obs"])

    if len(test_idx) > 0:
        logits_prop = get_test_logits_proposed(proposed["alpha_obs"], proposed["beta_obs"], test_idx)
        auc_prop = compute_auc_tensor(dyn_adj[test_idx], logits_prop, self_loops=bool(cfg.get("self_loops", False)))
    else:
        auc_prop = float("nan")

    results = [("Proposed", auc_prop)]


    try:
        line_out = run_line(dyn_adj, train_idx, cfg, mode=args.baseline_mode)
        np.save(out_dir / "line_src.npy", line_out["src_emb"])
        np.save(out_dir / "line_dst.npy", line_out["dst_emb"])
        if len(test_idx) > 0:
            logits_line = get_test_logits_line(line_out, test_idx=test_idx)
            auc_line = compute_auc_tensor(dyn_adj[test_idx], logits_line, self_loops=bool(cfg.get("self_loops", False)))
        else:
            auc_line = float("nan")
        results.append(("LINE", auc_line))
    except Exception as e:
        print(f"[WARN] LINE failed: {e}")
        results.append(("LINE", float("nan")))


    try:
        dw_out = run_deepwalk(dyn_adj, train_idx, cfg, mode=args.baseline_mode)
        np.save(out_dir / "deepwalk_emb.npy", dw_out["emb"])
        if len(test_idx) > 0:
            logits_dw = get_test_logits_singleemb(dw_out, test_idx=test_idx)
            auc_dw = compute_auc_tensor(dyn_adj[test_idx], logits_dw, self_loops=bool(cfg.get("self_loops", False)))
        else:
            auc_dw = float("nan")
        results.append(("DeepWalk", auc_dw))
    except Exception as e:
        print(f"[WARN] DeepWalk failed: {e}")
        results.append(("DeepWalk", float("nan")))


    try:
        n2v_out = run_dynnode2vec(dyn_adj, train_idx, cfg, mode=args.baseline_mode)
        np.save(out_dir / "dynnode2vec_emb.npy", n2v_out["emb"])
        if len(test_idx) > 0:
            logits_n2v = get_test_logits_singleemb(n2v_out, test_idx=test_idx)
            auc_n2v = compute_auc_tensor(dyn_adj[test_idx], logits_n2v, self_loops=bool(cfg.get("self_loops", False)))
        else:
            auc_n2v = float("nan")
        results.append(("DynNode2Vec", auc_n2v))
    except Exception as e:
        print(f"[WARN] DynNode2Vec failed: {e}")
        results.append(("DynNode2Vec", float("nan")))


    metrics = {
        "adj_file": str(args.adj_file),
        "times_file": str(args.times_file) if args.times_file else None,
        "T": int(T),
        "M": int(M),
        "split": args.split,
        "train_portion": float(args.train_portion),
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "baseline_mode": args.baseline_mode,
        "auc": {name: float(val) for name, val in results},
    }
    with open(out_dir / "overall_results.json", "w") as f:
        json.dump(metrics, f, indent=2)


    import csv
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "auc"])
        for name, auc in results:
            w.writerow([name, auc])

    print("==== AUC Summary ====")
    for name, auc in results:
        print(f"{name:12s}  AUC={auc:.6f}")


if __name__ == "__main__":
    main()
