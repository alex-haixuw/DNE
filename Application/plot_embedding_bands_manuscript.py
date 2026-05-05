import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import matplotlib as mpl


mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
mpl.rcParams['mathtext.fontset'] = 'dejavuserif'
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.labelsize'] = 10
mpl.rcParams['axes.titlesize'] = 11
mpl.rcParams['xtick.labelsize'] = 9
mpl.rcParams['ytick.labelsize'] = 9
mpl.rcParams['legend.fontsize'] = 9
mpl.rcParams['axes.linewidth'] = 1.0
mpl.rcParams['xtick.major.width'] = 1.0
mpl.rcParams['ytick.major.width'] = 1.0
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


def compute_cluster_bands(embeddings, z, dim=0):
    """Compute mean and std for each cluster at each time point."""
    T, N, D = embeddings.shape
    clusters = np.unique(z)

    bands = {}
    for c in clusters:
        mask = (z == c)
        vals = embeddings[:, mask, dim]

        mean = vals.mean(axis=1)
        std = vals.std(axis=1)

        bands[c] = {
            'mean': mean,
            'std': std,
            'lower': mean - std,
            'upper': mean + std,
            'n_nodes': mask.sum()
        }

    return bands


def main():

    alpha = np.load('D:/Dropbox/DNEfull/DNE_JCGS_rr_codes/Application/results_interpolation/proposed_alpha.npy')
    beta = np.load('D:/Dropbox/DNEfull/DNE_JCGS_rr_codes/Application/results_interpolation/proposed_beta.npy')

    T, N, D = alpha.shape
    times = np.arange(T)

    print(f"Data: T={T}, N={N}, D={D}")


    n_clusters = 3
    combined = np.concatenate([alpha.mean(axis=0), beta.mean(axis=0)], axis=1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    z = kmeans.fit_predict(combined)

    print(f"Cluster sizes: {[np.sum(z == c) for c in range(n_clusters)]}")


    alpha_colors = ['#1f77b4', '#2ca02c', '#9467bd']

    beta_colors = ['#d62728', '#ff7f0e', '#8c564b']

    fill_alpha = 0.25


    fig, axes = plt.subplots(2, D, figsize=(16, 6.5))
    plt.subplots_adjust(hspace=0.45, wspace=0.35, right=0.98, left=0.05, top=0.94, bottom=0.10)


    alpha_handles = []
    beta_handles = []
    cluster_labels = [f'Cluster {c+1} (n={np.sum(z == c)})' for c in range(n_clusters)]

    for col in range(D):
        dim = col


        ax = axes[0, col]
        bands_alpha = compute_cluster_bands(alpha, z, dim=dim)

        for c in sorted(bands_alpha.keys()):
            band = bands_alpha[c]
            color = alpha_colors[c]

            line, = ax.plot(times, band['mean'], color=color, linewidth=1.5)
            ax.fill_between(times, band['lower'], band['upper'],
                           color=color, alpha=fill_alpha)

            if col == 0:
                alpha_handles.append(line)

        if col == 0:
            ax.set_ylabel(r'$\mathbf{\alpha(t)}$', fontweight='bold', fontsize=11)
        ax.set_xlabel('Time', fontweight='bold', fontsize=10)
        ax.set_title(f'Dimension {dim+1}', fontweight='bold', fontsize=11, pad=8)


        ax.tick_params(axis='both', which='major', labelsize=9, width=1.0)
        for tick in ax.get_xticklabels():
            tick.set_fontweight('bold')
        for tick in ax.get_yticklabels():
            tick.set_fontweight('bold')

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_xlim(0, T-1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)


        ax = axes[1, col]
        bands_beta = compute_cluster_bands(beta, z, dim=dim)

        for c in sorted(bands_beta.keys()):
            band = bands_beta[c]
            color = beta_colors[c]

            line, = ax.plot(times, band['mean'], color=color, linewidth=1.5)
            ax.fill_between(times, band['lower'], band['upper'],
                           color=color, alpha=fill_alpha)

            if col == 0:
                beta_handles.append(line)

        if col == 0:
            ax.set_ylabel(r'$\mathbf{\beta(t)}$', fontweight='bold', fontsize=11)
        ax.set_xlabel('Time', fontweight='bold', fontsize=10)


        ax.tick_params(axis='both', which='major', labelsize=9, width=1.0)
        for tick in ax.get_xticklabels():
            tick.set_fontweight('bold')
        for tick in ax.get_yticklabels():
            tick.set_fontweight('bold')

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_xlim(0, T-1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)


    legend_alpha = fig.legend(alpha_handles, cluster_labels,
                               loc='center',
                               bbox_to_anchor=(0.515, 0.515),
                               ncol=3,                     
                               frameon=True,
                               edgecolor='gray',
                               fancybox=False,
                               framealpha=1.0,
                               columnspacing=2.0,
                               handlelength=2.5)
    legend_alpha.get_frame().set_linewidth(1.0)


    legend_beta = fig.legend(beta_handles, cluster_labels,
                              loc='center',
                              bbox_to_anchor=(0.515, 0.01),
                              ncol=3,                     
                              frameon=True,
                              edgecolor='gray',
                              fancybox=False,
                              framealpha=1.0,
                              columnspacing=2.0,
                              handlelength=2.5)
    legend_beta.get_frame().set_linewidth(1.0)


    out_path = 'D:/Dropbox/DNEfull/DNE_JCGS_rr_codes/Application/embedding_bands_manuscript.pdf'
    plt.savefig(out_path, format='pdf', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"\nSaved: {out_path}")


    out_png = 'D:/Dropbox/DNEfull/DNE_JCGS_rr_codes/Application/embedding_bands_manuscript.png'
    plt.savefig(out_png, format='png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Saved: {out_png}")

    plt.show()


if __name__ == '__main__':
    main()
