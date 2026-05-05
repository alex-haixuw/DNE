import numpy as np 
import matplotlib 
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from dyn_heatmap import plot_activity_heatmap
from dyn_heatmap import *
import glob
import os
networkdata = np.load('antdynmat1.npy')


fig1 = plot_snapshots_small_multiples(
    networkdata,
    days=[0, 5, 10, 20, 30, 40],           
    ncols=3,
    edge_keep_method="topk",
    edge_topk=3,
    directed=True
)

fig1.savefig('ant_snapshots.pdf', dpi=300,bbox_inches='tight')


fig2, axes = plt.subplots(figsize=(20, 8), nrows = 1, ncols = 3)


act_total, order, act_plot = plot_activity_heatmap(networkdata, mode="total", log1p=True, sort_by="total")


img = axes[0].imshow(act_plot, aspect="auto", interpolation="nearest")


cbar = fig2.colorbar(img, extend='both', ax=axes[0], fraction=0.046, pad=0.04, shrink=0.5)
cbar.set_label(("log(1+activity)" ), weight='bold')


axes[0].set_xlabel("Time (t)", weight='bold')
axes[0].set_ylabel("Ant (sorted)", weight='bold')
day_labels = [str(t) for t in range(networkdata.shape[0])]
ant_labels = [str(i) for i in range(networkdata.shape[1])]


max_xticks = 10
xticks = np.linspace(0, networkdata.shape[0] - 1, min(networkdata.shape[0], max_xticks), dtype=int)
axes[0].set_xticks(xticks)
axes[0].set_xticklabels([day_labels[i] for i in xticks], rotation=0, weight='bold')
max_yticks = 12
yticks = np.linspace(0, networkdata.shape[1] - 1, min(networkdata.shape[1], max_yticks), dtype=int)

orig_indices = order[yticks]
axes[0].set_yticks(yticks)
axes[0].set_yticklabels([ant_labels[i] for i in orig_indices], weight='bold')


J = jaccard_matrix(edge_sets_from_adjacency(networkdata)[0])


axes[1].imshow(J, cmap='viridis', aspect='auto')
cbar = plt.colorbar(axes[1].images[0], ax=axes[1], label='Similarity between time points')
axes[1].set_xlabel('Time Point', fontweight='bold')
axes[1].set_ylabel('Time Point', fontweight='bold')

"""
plot_jaccard_heatmap(J)
E_top, _ = edge_sets_from_adjacency(networkdata, top_k=500, threshold=1e-12)
J_top = jaccard_matrix(E_top)
plot_jaccard_heatmap(J_top, title="Top-500 edges Jaccard similarity")


lags, pers = edge_persistence_curve(E_top,max_lag=14, normalize_by="Et")
plot_persistence_curve(lags, pers)

day = 1
edges = top_edges_table(networkdata, day, top_k=20, threshold=1e-12, directed=True)
for (i, j, w) in edges:
    print(f"day {day}: {i} -> {j}, weight={w:.3g}")
"""


data_files = glob.glob('antdynmat*.npy')
data_files.sort()  


for i, file in enumerate(data_files[:6]):
    data = np.load(file)
    n_nodes = data.shape[1]
    n_days = data.shape[0]

    degrees_over_time = []
    for day in range(n_days):
        adj_matrix = data[day]
        total_degree = np.sum(adj_matrix)
        degrees_over_time.append(np.sum(total_degree))

    colony_name = os.path.basename(file).replace('.npy', '').replace('antdynmat', 'Colony ')
    axes[2].plot(range(n_days), degrees_over_time, label=colony_name, marker='o', markersize=3)

axes[2].set_xlabel('Days', fontweight='bold', fontsize=14)
axes[2].set_ylabel('Network Degree', fontweight='bold', fontsize=14)
axes[2].legend(fontsize=12)

fig2.tight_layout()
fig2.savefig('datafig.pdf', dpi=300,bbox_inches='tight')