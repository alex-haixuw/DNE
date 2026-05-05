import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from pathlib import Path


def select_k_bic(X, k_range=range(2, 11), random_state=42):
    """
    Select K using BIC from Gaussian Mixture Model.
    Lower BIC is better (balances fit vs complexity).

    Parameters
    ----------
    X : ndarray (N, D)
        Embedding matrix
    k_range : range
        Range of K values to try

    Returns
    -------
    best_k : int
    scores : dict with BIC and AIC for each K
    """
    bics = []
    aics = []

    for k in k_range:
        gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=5)
        gmm.fit(X)
        bics.append(gmm.bic(X))
        aics.append(gmm.aic(X))

    best_k_bic = k_range[np.argmin(bics)]
    best_k_aic = k_range[np.argmin(aics)]

    return {
        'best_k_bic': best_k_bic,
        'best_k_aic': best_k_aic,
        'bic': dict(zip(k_range, bics)),
        'aic': dict(zip(k_range, aics))
    }


def select_k_silhouette(X, k_range=range(2, 11), random_state=42):
    """
    Select K using silhouette score.
    Higher silhouette is better.
    """
    scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        scores.append(silhouette_score(X, labels))

    best_k = k_range[np.argmax(scores)]

    return {
        'best_k': best_k,
        'scores': dict(zip(k_range, scores))
    }


def select_k_stability(X, k_range=range(2, 11), n_runs=20, subsample_frac=0.8, random_state=42):
    """
    Select K based on clustering stability.

    For each K, run clustering multiple times on subsamples.
    Measure how consistent the clustering is using Adjusted Rand Index.
    Choose K with highest average stability.
    """
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    n_subsample = int(n_samples * subsample_frac)

    stability_scores = []

    for k in k_range:

        all_labels = []
        subsample_indices = []

        for run in range(n_runs):
            idx = rng.choice(n_samples, size=n_subsample, replace=False)
            subsample_indices.append(idx)

            km = KMeans(n_clusters=k, random_state=run, n_init=5)
            labels = km.fit_predict(X[idx])
            all_labels.append((idx, labels))


        aris = []
        for i in range(n_runs):
            for j in range(i+1, n_runs):
                idx_i, labels_i = all_labels[i]
                idx_j, labels_j = all_labels[j]


                common = np.intersect1d(idx_i, idx_j)
                if len(common) < 10:
                    continue


                mask_i = np.isin(idx_i, common)
                mask_j = np.isin(idx_j, common)


                order_i = np.argsort(idx_i[mask_i])
                order_j = np.argsort(idx_j[mask_j])

                labels_i_common = labels_i[mask_i][order_i]
                labels_j_common = labels_j[mask_j][order_j]

                ari = adjusted_rand_score(labels_i_common, labels_j_common)
                aris.append(ari)

        stability_scores.append(np.mean(aris) if aris else 0)

    best_k = k_range[np.argmax(stability_scores)]

    return {
        'best_k': best_k,
        'scores': dict(zip(k_range, stability_scores))
    }


def select_k_gap_statistic(X, k_range=range(2, 11), n_refs=10, random_state=42):
    """
    Select K using Gap Statistic.

    Compares within-cluster dispersion to that expected under null reference.
    Choose smallest K where gap(K) >= gap(K+1) - std(K+1).
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape


    mins = X.min(axis=0)
    maxs = X.max(axis=0)

    def compute_wk(X, labels, centers):
        """Within-cluster sum of squares."""
        wk = 0
        for k in range(len(centers)):
            mask = labels == k
            if mask.sum() > 0:
                wk += np.sum((X[mask] - centers[k])**2)
        return wk

    log_wks = []
    log_wks_ref = []
    sk = []

    for k in k_range:

        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        wk = compute_wk(X, labels, km.cluster_centers_)
        log_wks.append(np.log(wk + 1e-10))


        ref_log_wks = []
        for _ in range(n_refs):
            X_ref = rng.uniform(mins, maxs, size=(n_samples, n_features))
            km_ref = KMeans(n_clusters=k, random_state=random_state, n_init=5)
            labels_ref = km_ref.fit_predict(X_ref)
            wk_ref = compute_wk(X_ref, labels_ref, km_ref.cluster_centers_)
            ref_log_wks.append(np.log(wk_ref + 1e-10))

        log_wks_ref.append(np.mean(ref_log_wks))
        sk.append(np.std(ref_log_wks) * np.sqrt(1 + 1/n_refs))


    gaps = np.array(log_wks_ref) - np.array(log_wks)


    best_k = k_range[-1]
    for i, k in enumerate(k_range[:-1]):
        if gaps[i] >= gaps[i+1] - sk[i+1]:
            best_k = k
            break

    return {
        'best_k': best_k,
        'gaps': dict(zip(k_range, gaps)),
        'sk': dict(zip(k_range, sk))
    }


def select_k_eigengap(X, k_max=10):
    """
    Select K using eigengap heuristic on similarity matrix.

    Look for largest gap in eigenvalues of similarity/affinity matrix.
    """
    from sklearn.metrics.pairwise import rbf_kernel


    gamma = 1.0 / X.shape[1]                     
    S = rbf_kernel(X, gamma=gamma)


    D = np.diag(S.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(S.sum(axis=1), 1e-10)))
    L_norm = np.eye(X.shape[0]) - D_inv_sqrt @ S @ D_inv_sqrt


    eigvals = np.linalg.eigvalsh(L_norm)
    eigvals = np.sort(eigvals)[:k_max+1]


    gaps = np.diff(eigvals)
    best_k = np.argmax(gaps[:k_max-1]) + 2                                

    return {
        'best_k': best_k,
        'eigenvalues': eigvals,
        'gaps': gaps
    }


def auto_select_k(X, name="embedding", k_range=range(2, 11), methods=None, random_state=42):
    """
    Run multiple methods and return consensus.

    Parameters
    ----------
    X : ndarray (N, D)
    name : str
        Name for printing
    k_range : range
    methods : list of str, optional
        Methods to use. Default: all

    Returns
    -------
    results : dict with all method results and consensus
    """
    if methods is None:
        methods = ['bic', 'silhouette', 'stability', 'gap', 'eigengap']

    results = {'name': name}
    votes = []

    print(f"\n{'='*60}")
    print(f"Automatic K Selection for {name}")
    print(f"{'='*60}")

    if 'bic' in methods:
        print("\n[1] BIC (Gaussian Mixture Model)...")
        res = select_k_bic(X, k_range, random_state)
        results['bic'] = res
        votes.append(res['best_k_bic'])
        print(f"    Best K by BIC: {res['best_k_bic']}")
        print(f"    Best K by AIC: {res['best_k_aic']}")

    if 'silhouette' in methods:
        print("\n[2] Silhouette Score...")
        res = select_k_silhouette(X, k_range, random_state)
        results['silhouette'] = res
        votes.append(res['best_k'])
        print(f"    Best K: {res['best_k']} (score={res['scores'][res['best_k']]:.4f})")

    if 'stability' in methods:
        print("\n[3] Stability-Based Selection...")
        res = select_k_stability(X, k_range, random_state=random_state)
        results['stability'] = res
        votes.append(res['best_k'])
        print(f"    Best K: {res['best_k']} (stability={res['scores'][res['best_k']]:.4f})")

    if 'gap' in methods:
        print("\n[4] Gap Statistic...")
        res = select_k_gap_statistic(X, k_range, random_state=random_state)
        results['gap'] = res
        votes.append(res['best_k'])
        print(f"    Best K: {res['best_k']}")

    if 'eigengap' in methods:
        print("\n[5] Eigengap Heuristic...")
        res = select_k_eigengap(X, k_max=max(k_range))
        results['eigengap'] = res
        votes.append(res['best_k'])
        print(f"    Best K: {res['best_k']}")


    from collections import Counter
    vote_counts = Counter(votes)
    consensus_k = vote_counts.most_common(1)[0][0]

    results['votes'] = votes
    results['consensus_k'] = consensus_k

    print(f"\n{'='*60}")
    print(f"CONSENSUS for {name}")
    print(f"{'='*60}")
    print(f"Votes: {dict(vote_counts)}")
    print(f"Selected K: {consensus_k}")

    return results


def plot_selection_results(results_alpha, results_beta, k_range, out_path):
    """Plot all selection criteria."""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    for row, (results, name) in enumerate([(results_alpha, 'Alpha'), (results_beta, 'Beta')]):

        if 'bic' in results:
            ax = axes[row, 0]
            ks = list(results['bic']['bic'].keys())
            bics = list(results['bic']['bic'].values())
            ax.plot(ks, bics, 'o-')
            ax.axvline(results['bic']['best_k_bic'], color='r', linestyle='--',
                      label=f"Best={results['bic']['best_k_bic']}")
            ax.set_xlabel('K')
            ax.set_ylabel('BIC')
            ax.set_title(f'{name}: BIC (lower=better)')
            ax.legend()
            ax.grid(True, alpha=0.3)


        if 'silhouette' in results:
            ax = axes[row, 1]
            ks = list(results['silhouette']['scores'].keys())
            scores = list(results['silhouette']['scores'].values())
            ax.plot(ks, scores, 'o-')
            ax.axvline(results['silhouette']['best_k'], color='r', linestyle='--',
                      label=f"Best={results['silhouette']['best_k']}")
            ax.set_xlabel('K')
            ax.set_ylabel('Silhouette')
            ax.set_title(f'{name}: Silhouette (higher=better)')
            ax.legend()
            ax.grid(True, alpha=0.3)


        if 'stability' in results:
            ax = axes[row, 2]
            ks = list(results['stability']['scores'].keys())
            scores = list(results['stability']['scores'].values())
            ax.plot(ks, scores, 'o-')
            ax.axvline(results['stability']['best_k'], color='r', linestyle='--',
                      label=f"Best={results['stability']['best_k']}")
            ax.set_xlabel('K')
            ax.set_ylabel('Stability (ARI)')
            ax.set_title(f'{name}: Stability (higher=better)')
            ax.legend()
            ax.grid(True, alpha=0.3)


        if 'gap' in results:
            ax = axes[row, 3]
            ks = list(results['gap']['gaps'].keys())
            gaps = list(results['gap']['gaps'].values())
            ax.plot(ks, gaps, 'o-')
            ax.axvline(results['gap']['best_k'], color='r', linestyle='--',
                      label=f"Best={results['gap']['best_k']}")
            ax.set_xlabel('K')
            ax.set_ylabel('Gap')
            ax.set_title(f'{name}: Gap Statistic')
            ax.legend()
            ax.grid(True, alpha=0.3)


        if 'eigengap' in results:
            ax = axes[row, 4]
            eigvals = results['eigengap']['eigenvalues']
            ax.plot(range(1, len(eigvals)+1), eigvals, 'o-')
            ax.axvline(results['eigengap']['best_k'], color='r', linestyle='--',
                      label=f"Best={results['eigengap']['best_k']}")
            ax.set_xlabel('Index')
            ax.set_ylabel('Eigenvalue')
            ax.set_title(f'{name}: Eigengap')
            ax.legend()
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Automatic cluster selection for embeddings')
    parser.add_argument('--alpha', type=str, default='results_interpolation/proposed_alpha.npy')
    parser.add_argument('--beta', type=str, default='results_interpolation/proposed_beta.npy')
    parser.add_argument('--k_min', type=int, default=2)
    parser.add_argument('--k_max', type=int, default=10)
    parser.add_argument('--out', type=str, default='cluster_selection_auto.pdf')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()


    alpha = np.load(args.alpha)
    beta = np.load(args.beta)

    T, N, D = alpha.shape
    print(f"Loaded: T={T}, N={N}, D={D}")


    alpha_mean = alpha.mean(axis=0)
    beta_mean = beta.mean(axis=0)

    k_range = range(args.k_min, args.k_max + 1)


    results_alpha = auto_select_k(alpha_mean, name="Alpha (Sender)",
                                   k_range=k_range, random_state=args.seed)


    results_beta = auto_select_k(beta_mean, name="Beta (Receiver)",
                                  k_range=k_range, random_state=args.seed)


    print("\n" + "="*60)
    print("FINAL RECOMMENDATION")
    print("="*60)
    print(f"Alpha (Sender) clusters:   K = {results_alpha['consensus_k']}")
    print(f"Beta (Receiver) clusters:  K = {results_beta['consensus_k']}")

    if results_alpha['consensus_k'] != results_beta['consensus_k']:
        print("\nNote: Different K recommended for alpha and beta!")
        print("This suggests sender/receiver roles have different structure.")


    plot_selection_results(results_alpha, results_beta, k_range, args.out)

    return results_alpha, results_beta


if __name__ == '__main__':
    main()
