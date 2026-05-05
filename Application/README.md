# Ant Colony Application

Reproduction of the application results in the manuscript — dynamic node embeddings on the directed ant interaction networks of \cite{antnet} (six colonies, 41 daily snapshots each).

## Folder layout

```
Application/
├── antdynmat1.npy ... antdynmat6.npy        # one (T, M, M) tensor per colony
├── insecta-ant-colony{1..6}.edges           # raw edge lists (source data)
├── config.yaml                              # central hyperparameter file
│
├── run_application.py          # main script — proposed + 3 baselines
├── dynamic_embedding_utils.py               # B-spline basis + DynamicBilinearModel
├── dneutils.py                              # AUC / MRR / Hits@K helpers
├── deepwalk_dynamic.py                      # DeepWalk baseline
├── dynnode2vec_dynamic.py                   # Dynnode2vec baseline
├── LINE.py                                  # LINE baseline
│
├── auto_select_clusters.py                  # k-selection for k-means on embeddings
├── plot_embedding_bands_manuscript.py       # publication-quality figure
├── plot_embedding_bands.py                  # generic version with CLI flags
├── dyn_heatmap.py                           # activity heatmap utilities
└── run_dynnet_pipeline.py                   # alternative driver (temporal split)
```

The 6 colonies have **113, 131, 160, 102, 152, 164** ants respectively, all observed over T=41 days.

## Running the pipeline

A single colony / single rep:

```bat
python run_application.py --adj_file antdynmat1.npy
```

This trains the proposed B-spline model + LINE / DeepWalk / Dynnode2vec on colony 1 and writes results to `results_interpolation/`.

Manuscript-grade run for one colony (20 reps, 1000 epochs, latent D=6, 8 internal knots):

```bat
python run_application.py ^
  --adj_file antdynmat1.npy ^
  --n_reps 20 --epochs 1000 ^
  --latentD 6 --knots 8 ^
  --train_portion 0.8 --seed 123 ^
  --out_dir results_interpolation_c1
```

Repeat for `antdynmat2.npy` … `antdynmat6.npy`, varying `--out_dir` so the six output folders do not overwrite each other.

Quick smoke test (1 rep, 200 epochs):

```bat
python run_application.py --adj_file antdynmat1.npy --epochs 200 --n_reps 1
```

## Outputs

`run_application.py` writes into `--out_dir`:

| File | Contents |
|------|----------|
| `interpolation_results.json` | per-rep metrics (AUC-ROC, AUC-PR, neg-sampled AUC, MRR, Hits@K) for all four methods + run config |
| `summary_stats.json`         | mean and SD across reps (only when `n_reps > 1`) |
| `proposed_alpha.npy`         | learned sender embeddings, shape (T, M, latentD) |
| `proposed_beta.npy`          | learned receiver embeddings, shape (T, M, latentD) |


## Dependencies

Python 3.10+ with `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `networkx`, `gensim`, `torch`, `pyyaml`. GPU optional (set `cpu: true` in `config.yaml` to disable).
