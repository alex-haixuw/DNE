import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from pathlib import Path


def cluster_embeddings(embeddings, n_clusters, seed=42):
    """
    Cluster nodes based on time-averaged embeddings.

    Parameters
    ----------
    embeddings : ndarray (T, N, D)
    n_clusters : int

    Returns
    -------
    z : ndarray (N,) cluster labels
    """
    emb_mean = embeddings.mean(axis=0)          
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    z = kmeans.fit_predict(emb_mean)
    return z


def compute_cluster_bands(embeddings, z, dim=0):
    """
    Compute mean and std for each cluster at each time point for a given dimension.

    Parameters
    ----------
    embeddings : ndarray (T, N, D)
    z : ndarray (N,) cluster labels
    dim : int, which dimension to analyze

    Returns
    -------
    dict : {cluster_id: {'mean': (T,), 'std': (T,), 'lower': (T,), 'upper': (T,)}}
    """
    T, N, D = embeddings.shape
    clusters = np.unique(z)

    bands = {}
    for c in clusters:
        mask = (z == c)

        vals = embeddings[:, mask, dim]

        mean = vals.mean(axis=1)        
        std = vals.std(axis=1)          


        q25 = np.percentile(vals, 25, axis=1)
        q75 = np.percentile(vals, 75, axis=1)

        bands[c] = {
            'mean': mean,
            'std': std,
            'lower_std': mean - std,
            'upper_std': mean + std,
            'q25': q25,
            'q75': q75,
            'min': vals.min(axis=1),
            'max': vals.max(axis=1),
            'n_nodes': mask.sum()
        }

    return bands


def plot_bands(times, bands, title, ylabel, ax, band_type='std', alpha_fill=0.3):
    """
    Plot band for each cluster.

    Parameters
    ----------
    times : ndarray (T,)
    bands : dict from compute_cluster_bands
    title : str
    ylabel : str
    ax : matplotlib axis
    band_type : 'std' for mean±std, 'quantile' for IQR, 'minmax' for full range
    alpha_fill : float, transparency of shaded region
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(bands)))

    for i, (c, band) in enumerate(sorted(bands.items())):
        color = colors[i]
        label = f'Cluster {c} (n={band["n_nodes"]})'


        ax.plot(times, band['mean'], color=color, linewidth=2, label=label)


        if band_type == 'std':
            ax.fill_between(times, band['lower_std'], band['upper_std'],
                           color=color, alpha=alpha_fill)
        elif band_type == 'quantile':
            ax.fill_between(times, band['q25'], band['q75'],
                           color=color, alpha=alpha_fill)
        elif band_type == 'minmax':
            ax.fill_between(times, band['min'], band['max'],
                           color=color, alpha=alpha_fill)

    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser(description='Plot embedding band plots by cluster')
    parser.add_argument('--alpha', type=str, default='results_interpolation/proposed_alpha.npy',
                        help='Path to alpha embeddings (T, N, D)')
    parser.add_argument('--beta', type=str, default='results_interpolation/proposed_beta.npy',
                        help='Path to beta embeddings (T, N, D)')
    parser.add_argument('--n_clusters', type=int, default=4,
                        help='Number of clusters')
    parser.add_argument('--band_type', type=str, default='std',
                        choices=['std', 'quantile', 'minmax'],
                        help='Band type: std (mean±std), quantile (IQR), minmax')
    parser.add_argument('--dims', type=int, nargs='+', default=[0, 1],
                        help='Dimensions to plot (default: 0 1)')
    parser.add_argument('--out', type=str, default='embedding_bands.pdf',
                        help='Output file')
    parser.add_argument('--separate_clustering', action='store_true',
                        help='Cluster alpha and beta separately (default: same clustering)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()


    alpha = np.load(args.alpha)             
    beta = np.load(args.beta)

    T, N, D = alpha.shape
    times = np.arange(T)

    print(f"Loaded embeddings: T={T}, N={N}, D={D}")
    print(f"Clustering into {args.n_clusters} clusters")
    print(f"Plotting dimensions: {args.dims}")
    print(f"Band type: {args.band_type}")


    if args.separate_clustering:
        z_alpha = cluster_embeddings(alpha, args.n_clusters, args.seed)
        z_beta = cluster_embeddings(beta, args.n_clusters, args.seed)
        print("Using separate clustering for alpha and beta")
    else:

        combined = np.concatenate([alpha.mean(axis=0), beta.mean(axis=0)], axis=1)
        kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.seed, n_init=10)
        z_alpha = z_beta = kmeans.fit_predict(combined)
        print("Using same clustering for alpha and beta (based on combined)")


    print("\nCluster sizes:")
    for c in range(args.n_clusters):
        print(f"  Cluster {c}: {(z_alpha == c).sum()} nodes")


    n_dims = len(args.dims)
    fig, axes = plt.subplots(2, n_dims, figsize=(6*n_dims, 10))

    if n_dims == 1:
        axes = axes.reshape(2, 1)


    for i, dim in enumerate(args.dims):
        bands_alpha = compute_cluster_bands(alpha, z_alpha, dim=dim)
        plot_bands(times, bands_alpha,
                   f'Sender Embeddings (Alpha) - Dimension {dim+1}',
                   f'Alpha[:, :, {dim}]',
                   axes[0, i],
                   band_type=args.band_type)


    for i, dim in enumerate(args.dims):
        bands_beta = compute_cluster_bands(beta, z_beta, dim=dim)
        plot_bands(times, bands_beta,
                   f'Receiver Embeddings (Beta) - Dimension {dim+1}',
                   f'Beta[:, :, {dim}]',
                   axes[1, i],
                   band_type=args.band_type)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {args.out}")


    if D > 2:
        fig2, axes2 = plt.subplots(2, D, figsize=(4*D, 8))

        for dim in range(D):
            bands_alpha = compute_cluster_bands(alpha, z_alpha, dim=dim)
            bands_beta = compute_cluster_bands(beta, z_beta, dim=dim)

            plot_bands(times, bands_alpha, f'Alpha Dim {dim+1}', f'd={dim+1}',
                       axes2[0, dim], band_type=args.band_type)
            plot_bands(times, bands_beta, f'Beta Dim {dim+1}', f'd={dim+1}',
                       axes2[1, dim], band_type=args.band_type)


            if dim > 0:
                axes2[0, dim].get_legend().remove()
                axes2[1, dim].get_legend().remove()

        plt.tight_layout()
        out_all = args.out.replace('.pdf', '_all_dims.pdf')
        plt.savefig(out_all, dpi=150, bbox_inches='tight')
        print(f"Saved: {out_all}")

    plt.show()


if __name__ == '__main__':
    main()
