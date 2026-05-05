import argparse
import json
from pathlib import Path
import numpy as np
import torch

import dynamic_embedding_utils
import dneutils


def train_test_split_interpolation(times, train_portion=0.8, seed=123):
    """
    Split times for interpolation task.
    Endpoints always in train, random interior points for train/test.
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times)
    n_total = len(times)

    if n_total <= 2:
        return np.arange(n_total, dtype=int), np.array([], dtype=int)

    n_train = min(n_total, max(2, int(np.floor(n_total * train_portion))))


    interior = np.arange(1, n_total - 1, dtype=int)
    n_interior_train = max(0, n_train - 2)                    


    if n_interior_train > 0 and len(interior) > 0:
        chosen = rng.choice(interior, size=min(n_interior_train, len(interior)), replace=False)
    else:
        chosen = np.array([], dtype=int)


    train_idx = np.sort(np.concatenate([[0, n_total - 1], chosen])).astype(int)


    test_idx = np.setdiff1d(np.arange(n_total, dtype=int), train_idx)

    return train_idx, np.sort(test_idx)


def score_from_sender_receiver(sender, receiver):
    d = sender.shape[-1]
    scale = np.sqrt(max(d, 1))
    return np.einsum("...id,...jd->...ij", sender, receiver) / scale


def fit_proposed(dyn_adj, times, train_idx, cfg, device):
    """Fit proposed model on training times."""
    Y_np = dyn_adj
    T, M, _ = Y_np.shape


    deg_alpha = int(cfg.get("deg_alpha", 3))
    knots_alpha = int(cfg.get("knots_alpha", 8))
    deg_beta = int(cfg.get("deg_beta", 3))
    knots_beta = int(cfg.get("knots_beta", 8))


    Phi_all_a = dynamic_embedding_utils.build_bspline_basis(times, degree=deg_alpha, n_internal_knots=knots_alpha)
    Phi_all_b = dynamic_embedding_utils.build_bspline_basis(times, degree=deg_beta, n_internal_knots=knots_beta)


    Phi_train_a = torch.from_numpy(Phi_all_a[train_idx]).float().to(device)
    Phi_train_b = torch.from_numpy(Phi_all_b[train_idx]).float().to(device)


    G_alpha = torch.from_numpy(dynamic_embedding_utils.basis_norm_gram(Phi_all_a)).float().to(device)
    G_beta = torch.from_numpy(dynamic_embedding_utils.basis_norm_gram(Phi_all_b)).float().to(device)
    R_alpha = torch.from_numpy(dynamic_embedding_utils.basis_roughness_gram(times, Phi_all_a)).float().to(device)
    R_beta = torch.from_numpy(dynamic_embedding_utils.basis_roughness_gram(times, Phi_all_b)).float().to(device)

    K_alpha = Phi_all_a.shape[1]
    K_beta = Phi_all_b.shape[1]

    latentD = int(cfg.get("latentD", 6))

    model = dynamic_embedding_utils.DynamicBilinearModel(
        num_nodes=M,
        latentD=latentD,
        K_alpha=K_alpha,
        K_beta=K_beta,
        L_senders=1,
        Q_receivers=1,
        diag_zero=True,
        pos_weight=cfg.get("pos_weight", None),
    ).to(device)
    model.set_basis_mats(G_alpha=G_alpha, G_beta=G_beta, R_alpha=R_alpha, R_beta=R_beta)

    lr_alpha = float(cfg.get("lr_alpha", 0.01))
    lr_beta = float(cfg.get("lr_beta", 0.01))
    opt_alpha = torch.optim.AdamW([{"params": [model.Gamma_alpha]}, {"params": [model.C_alpha]}], lr=lr_alpha)
    opt_beta = torch.optim.AdamW([{"params": [model.Gamma_beta]}, {"params": [model.C_beta]}], lr=lr_beta)

    with torch.no_grad():
        model.z_alpha = torch.randint(low=0, high=model.L, size=(M,), device=device)
        model.z_beta = torch.randint(low=0, high=model.Q, size=(M,), device=device)
        model.recompute_centers()

    epochs = int(cfg.get("epochs", 1000))
    alpha_batch = int(cfg.get("alpha_batch", 10))
    beta_batch = int(cfg.get("beta_batch", 10))

    lam_rough_alpha = float(cfg.get("lambda_rough_alpha", 0.0))
    lam_rough_beta = float(cfg.get("lambda_rough_beta", 0.0))

    Y = torch.from_numpy(Y_np).to(device)
    Y_train = Y[train_idx]

    print_every = int(cfg.get("print_every", 200))

    model.train()
    for ep in range(1, epochs + 1):
        opt_alpha.zero_grad(set_to_none=True)
        loss_a = model.alpha_block_loss(
            Phi_train_a, Phi_train_b, Y_train,
            batch_size=alpha_batch,
            lam_rough_alpha=lam_rough_alpha,
        )
        loss_a.backward()
        opt_alpha.step()

        opt_beta.zero_grad(set_to_none=True)
        loss_b = model.beta_block_loss(
            Phi_train_a, Phi_train_b, Y_train,
            batch_size=beta_batch,
            lam_rough_beta=lam_rough_beta,
        )
        loss_b.backward()
        opt_beta.step()

        if print_every > 0 and (ep % print_every == 0 or ep == 1):
            print(f"[proposed] epoch {ep:04d}/{epochs}  loss_alpha={loss_a.item():.4f}  loss_beta={loss_b.item():.4f}")


    Phi_all_a_t = torch.from_numpy(Phi_all_a).float().to(device)
    Phi_all_b_t = torch.from_numpy(Phi_all_b).float().to(device)
    with torch.no_grad():
        alpha_all = model.compute_alpha_all(Phi_all_a_t, detach=True).cpu().numpy()
        beta_all = model.compute_beta_all(Phi_all_b_t, detach=True).cpu().numpy()

    return {"alpha_obs": alpha_all, "beta_obs": beta_all}


def aggregate_training_graph(dyn_adj, train_idx, method='union'):

    train_adj = dyn_adj[train_idx]

    if method == 'union':
        A_agg = np.any(train_adj > 0, axis=0).astype(int)
    elif method == 'intersection':
        A_agg = np.all(train_adj > 0, axis=0).astype(int)
    elif method == 'majority':
        A_agg = (np.mean(train_adj > 0, axis=0) > 0.5).astype(int)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

    return A_agg


def run_deepwalk_baseline(dyn_adj, train_idx, emb_dim=64, num_walks=10, walk_length=40):

    import networkx as nx
    from gensim.models import Word2Vec

    A_agg = aggregate_training_graph(dyn_adj, train_idx, method='union')
    G = nx.from_numpy_array(A_agg, create_using=nx.Graph)


    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        np.random.shuffle(nodes)
        for node in nodes:
            walk = [str(node)]
            current = node
            for _ in range(walk_length - 1):
                neighbors = list(G.neighbors(current))
                if not neighbors:
                    break
                current = np.random.choice(neighbors)
                walk.append(str(current))
            walks.append(walk)

    model = Word2Vec(walks, vector_size=emb_dim, window=5, sg=1, min_count=0, epochs=5, workers=1)

    M = A_agg.shape[0]
    emb = np.zeros((M, emb_dim))
    for node in range(M):
        emb[node] = model.wv[str(node)]

    return emb


def run_dynnode2vec_baseline(dyn_adj, train_idx, emb_dim=64, num_walks=10, walk_length=40, p=1.0, q=1.0):

    import networkx as nx
    from gensim.models import Word2Vec

    A_agg = aggregate_training_graph(dyn_adj, train_idx, method='union')
    G = nx.from_numpy_array(A_agg, create_using=nx.Graph)


    def get_alias_edge(src, dst):
        """Get transition probabilities for edge (src, dst)."""
        neighbors = list(G.neighbors(dst))
        if len(neighbors) == 0:
            return [], []

        unnormalized_probs = []
        for neighbor in neighbors:
            if neighbor == src:
                unnormalized_probs.append(1.0 / p)
            elif G.has_edge(neighbor, src):
                unnormalized_probs.append(1.0)
            else:
                unnormalized_probs.append(1.0 / q)

        norm = sum(unnormalized_probs)
        probs = [p / norm for p in unnormalized_probs]
        return neighbors, probs


    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        np.random.shuffle(nodes)
        for start in nodes:
            walk = [start]

            if len(list(G.neighbors(start))) == 0:
                walks.append([str(start)])
                continue


            first_neighbor = np.random.choice(list(G.neighbors(start)))
            walk.append(first_neighbor)


            for _ in range(walk_length - 2):
                cur = walk[-1]
                prev = walk[-2]
                neighbors, probs = get_alias_edge(prev, cur)
                if len(neighbors) == 0:
                    break
                next_node = np.random.choice(neighbors, p=probs)
                walk.append(next_node)

            walks.append([str(n) for n in walk])

    model = Word2Vec(walks, vector_size=emb_dim, window=5, sg=1, hs=0, negative=5,
                     min_count=0, epochs=5, workers=1)

    M = A_agg.shape[0]
    emb = np.zeros((M, emb_dim))
    for node in range(M):
        emb[node] = model.wv[str(node)]

    return emb


def run_line_baseline(dyn_adj, train_idx, emb_dim=64, epochs=5, neg_samples=5, lr=0.025):

    A_agg = aggregate_training_graph(dyn_adj, train_idx, method='union')
    M = A_agg.shape[0]


    edges = np.array(np.where(A_agg > 0)).T
    if len(edges) == 0:
        return np.random.randn(M, emb_dim) * 0.01, np.random.randn(M, emb_dim) * 0.01


    src_emb = np.random.randn(M, emb_dim) * 0.01
    dst_emb = np.random.randn(M, emb_dim) * 0.01


    degrees = A_agg.sum(axis=1) + A_agg.sum(axis=0)
    neg_probs = np.power(degrees, 0.75)
    neg_probs = neg_probs / neg_probs.sum()


    n_edges = len(edges)
    for epoch in range(epochs):
        np.random.shuffle(edges)
        for i, j in edges:

            score = np.dot(src_emb[i], dst_emb[j])
            sigmoid = 1.0 / (1.0 + np.exp(-np.clip(score, -10, 10)))
            grad = lr * (1 - sigmoid)
            src_emb[i] += grad * dst_emb[j]
            dst_emb[j] += grad * src_emb[i]


            neg_nodes = np.random.choice(M, size=neg_samples, p=neg_probs)
            for k in neg_nodes:
                score = np.dot(src_emb[i], dst_emb[k])
                sigmoid = 1.0 / (1.0 + np.exp(-np.clip(score, -10, 10)))
                grad = -lr * sigmoid
                src_emb[i] += grad * dst_emb[k]
                dst_emb[k] += grad * src_emb[i]

    return src_emb, dst_emb


def run_single_experiment(dyn_adj, times, train_portion, seed, cfg, device, verbose=True):
    """
    Run a single experiment with given seed.
    Returns dict of metrics for each method.
    """
    T, M, _ = dyn_adj.shape


    np.random.seed(seed)
    torch.manual_seed(seed)


    train_idx, test_idx = train_test_split_interpolation(times, train_portion, seed)

    if verbose:
        print(f"\n[Seed {seed}] Train: {len(train_idx)} times, Test: {len(test_idx)} times")


    if verbose:
        print(f"[Seed {seed}] Fitting proposed method...")
    proposed = fit_proposed(dyn_adj, times, train_idx, cfg, device)

    logits_proposed = score_from_sender_receiver(
        proposed["alpha_obs"][test_idx],
        proposed["beta_obs"][test_idx]
    )


    if verbose:
        print(f"[Seed {seed}] Fitting baselines...")


    dw_emb = run_deepwalk_baseline(dyn_adj, train_idx, emb_dim=64)
    logits_dw = np.broadcast_to(
        score_from_sender_receiver(dw_emb, dw_emb)[None],
        (len(test_idx), M, M)
    ).copy()


    n2v_emb = run_dynnode2vec_baseline(dyn_adj, train_idx, emb_dim=64, p=1.0, q=1.0)
    logits_n2v = np.broadcast_to(
        score_from_sender_receiver(n2v_emb, n2v_emb)[None],
        (len(test_idx), M, M)
    ).copy()


    line_src, line_dst = run_line_baseline(dyn_adj, train_idx, emb_dim=64, epochs=10)
    logits_line = np.broadcast_to(
        score_from_sender_receiver(line_src, line_dst)[None],
        (len(test_idx), M, M)
    ).copy()


    Y_test = dyn_adj[test_idx]

    all_methods = [
        ("Proposed", logits_proposed),
        ("DeepWalk", logits_dw),
        ("DynNode2Vec", logits_n2v),
        ("LINE", logits_line),
    ]

    results = {}
    for name, logits in all_methods:
        metrics = dneutils.compute_all_link_metrics(Y_test, logits)
        results[name] = metrics

    return results, train_idx, test_idx, proposed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adj_file", type=str, default="antdynmat1.npy")
    parser.add_argument("--train_portion", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--latentD", type=int, default=6)
    parser.add_argument("--knots", type=int, default=8)
    parser.add_argument("--out_dir", type=str, default="results_interpolation")
    parser.add_argument("--n_reps", type=int, default=1, help="Number of repetitions for statistical analysis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


    dyn_adj = np.load(args.adj_file)
    dyn_adj = (dyn_adj > 0).astype(np.int8)
    T, M, _ = dyn_adj.shape
    times = np.linspace(0, 1, T)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = {
        "epochs": args.epochs,
        "latentD": args.latentD,
        "knots_alpha": args.knots,
        "knots_beta": args.knots,
        "print_every": 200 if args.n_reps == 1 else 0,                                               
    }

    print("=" * 70)
    print("INTERPOLATION EXPERIMENT (Correct Split)")
    print("=" * 70)
    print()
    print("PROCEDURE:")
    print("-" * 70)
    print("1. Data Split (Interpolation):")
    print(f"   - Total time points: T={T}")
    print(f"   - Training portion: {args.train_portion*100:.0f}%")
    print(f"   - Endpoints (t=0 and t={T-1}) ALWAYS in training")
    print()
    print("2. Proposed Method:")
    print("   - Build B-spline basis spanning full time range [0, T-1]")
    print("   - Train on adjacency matrices at training times ONLY")
    print("   - Interpolate embeddings at test times via basis expansion")
    print()
    print("3. Baseline Methods (DeepWalk, DynNode2Vec, LINE):")
    print("=" * 70)
    print(f"\nDevice: {device}")
    print(f"Number of repetitions: {args.n_reps}")


    n_reps = args.n_reps
    all_results = []                                              
    methods = ["Proposed", "DeepWalk", "DynNode2Vec", "LINE"]
    metrics_list = ["auc_roc", "auc_pr", "auc_neg_sampled_1x", "mrr", "hits@100"]

    for rep in range(n_reps):
        seed = args.seed + rep
        print(f"\n{'='*70}")
        print(f"REPETITION {rep+1}/{n_reps} (seed={seed})")
        print("=" * 70)

        results, train_idx, test_idx, proposed = run_single_experiment(
            dyn_adj, times, args.train_portion, seed, cfg, device,
            verbose=(n_reps == 1)                               
        )
        all_results.append(results)


        if n_reps > 1:
            print(f"\n{'Method':<15} {'AUC-ROC':>10} {'AUC-PR':>10}")
            print("-" * 40)
            for name in methods:
                print(f"{name:<15} {results[name]['auc_roc']:>10.4f} {results[name]['auc_pr']:>10.4f}")


    print("\n" + "=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)


    summary_stats = {}
    for method in methods:
        summary_stats[method] = {}
        for metric in metrics_list:
            values = [r[method][metric] for r in all_results]
            summary_stats[method][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": values
            }


    if n_reps > 1:
        print(f"\nResults over {n_reps} repetitions (mean +/- std):")
        print()
        print(f"{'Method':<15} {'AUC-ROC':>18} {'AUC-PR':>18} {'Neg-Samp AUC':>18}")
        print("-" * 75)
        for method in methods:
            auc_m = summary_stats[method]['auc_roc']['mean']
            auc_s = summary_stats[method]['auc_roc']['std']
            pr_m = summary_stats[method]['auc_pr']['mean']
            pr_s = summary_stats[method]['auc_pr']['std']
            neg_m = summary_stats[method]['auc_neg_sampled_1x']['mean']
            neg_s = summary_stats[method]['auc_neg_sampled_1x']['std']
            print(f"{method:<15} {auc_m:>7.4f} +/- {auc_s:<6.4f} {pr_m:>7.4f} +/- {pr_s:<6.4f} {neg_m:>7.4f} +/- {neg_s:<6.4f}")

        print()
        print(f"{'Method':<15} {'MRR':>18} {'Hits@100':>18}")
        print("-" * 55)
        for method in methods:
            mrr_m = summary_stats[method]['mrr']['mean']
            mrr_s = summary_stats[method]['mrr']['std']
            hits_m = summary_stats[method]['hits@100']['mean']
            hits_s = summary_stats[method]['hits@100']['std']
            print(f"{method:<15} {mrr_m:>7.6f} +/- {mrr_s:<6.6f} {hits_m:>7.4f} +/- {hits_s:<6.4f}")
    else:

        results = all_results[0]
        print(f"\n{'Method':<15} {'AUC-ROC':>10} {'AUC-PR':>10} {'Neg-Samp AUC':>12} {'MRR':>12} {'Hits@100':>10}")
        print("-" * 75)
        for name in methods:
            metrics = results[name]
            print(f"{name:<15} {metrics['auc_roc']:>10.4f} {metrics['auc_pr']:>10.4f} "
                  f"{metrics['auc_neg_sampled_1x']:>12.4f} {metrics['mrr']:>12.6f} {metrics['hits@100']:>10.4f}")


        print("\n" + "-" * 70)
        print("Per-Time-Step AUC-ROC (Proposed Method):")
        print("-" * 70)

        logits_proposed = score_from_sender_receiver(
            proposed["alpha_obs"][test_idx],
            proposed["beta_obs"][test_idx]
        )
        dw_emb = run_deepwalk_baseline(dyn_adj, train_idx, emb_dim=64)
        logits_dw = np.broadcast_to(
            score_from_sender_receiver(dw_emb, dw_emb)[None],
            (len(test_idx), M, M)
        ).copy()

        for i, t in enumerate(test_idx):
            Y_t = dyn_adj[t:t+1]
            logits_t = logits_proposed[i:i+1]
            auc = dneutils.compute_auc_over_tensor(Y_t, logits_t, self_loops=False)
            auc_pr = dneutils.compute_auc_pr_tensor(Y_t, logits_t, self_loops=False)
            auc_dw = dneutils.compute_auc_over_tensor(Y_t, logits_dw[i:i+1], self_loops=False)
            print(f"  t={t:2d}: Proposed AUC={auc:.4f}, AUC-PR={auc_pr:.4f} | DeepWalk AUC={auc_dw:.4f}")


    results_file = out_dir / "interpolation_results.json"
    with open(results_file, "w") as f:
        json.dump({
            "procedure": {
                "split_type": "interpolation",
                "description": "Endpoints always in training, test on interior points",
                "train_portion": args.train_portion,
                "n_reps": n_reps,
                "base_seed": args.seed,
            },
            "train_idx": train_idx.tolist(),
            "test_idx": test_idx.tolist(),
            "all_results": all_results,
        }, f, indent=2)


    if n_reps > 1:
        summary_file = out_dir / "summary_stats.json"
        with open(summary_file, "w") as f:
            json.dump({
                "n_reps": n_reps,
                "base_seed": args.seed,
                "summary": summary_stats,
            }, f, indent=2)
        print(f"\nSummary statistics saved to: {summary_file}")


    np.save(out_dir / "proposed_alpha.npy", proposed["alpha_obs"])
    np.save(out_dir / "proposed_beta.npy", proposed["beta_obs"])

    print(f"Results saved to: {out_dir}")


    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if n_reps > 1:
        best_auc = max(summary_stats.items(), key=lambda x: x[1]['auc_roc']['mean'])
        best_pr = max(summary_stats.items(), key=lambda x: x[1]['auc_pr']['mean'])
        print(f"Best AUC-ROC: {best_auc[0]} ({best_auc[1]['auc_roc']['mean']:.4f} +/- {best_auc[1]['auc_roc']['std']:.4f})")
        print(f"Best AUC-PR:  {best_pr[0]} ({best_pr[1]['auc_pr']['mean']:.4f} +/- {best_pr[1]['auc_pr']['std']:.4f})")
    else:
        results = all_results[0]
        best_auc = max(results.items(), key=lambda x: x[1]['auc_roc'])
        best_pr = max(results.items(), key=lambda x: x[1]['auc_pr'])
        print(f"Best AUC-ROC: {best_auc[0]} ({best_auc[1]['auc_roc']:.4f})")
        print(f"Best AUC-PR:  {best_pr[0]} ({best_pr[1]['auc_pr']:.4f})")


if __name__ == "__main__":
    main()
