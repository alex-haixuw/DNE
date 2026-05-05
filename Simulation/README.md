# Simulation Studies

Reproduction of the simulation tables in the manuscript (`tab:sim_uniform_main` for the uniform time grid, `tab:sim_random_supp` for the random time grid).

## Folder layout

```
Simulation/
├── Uniform/
│   ├── Scenario1/   # baseline
│   ├── Scenario2/   # seasonal misspecification
│   └── Scenario3/   # regime / block-structure misspecification
└── Random/
    ├── Scenario1/
    ├── Scenario2/
    └── Scenario3/
```

The `Uniform/` folders use evenly spaced time points; `Random/` folders draw time points uniformly on `[0, 1]`. Each of the six scenario folders is self-contained — same set of scripts, configs, and `runall_*.bat`.

## Configuration files

Each scenario folder ships with one YAML config that controls the simulator, the proposed model, and the three baselines (LINE, DeepWalk, Dynnode2vec):

| Scenario | Config file | Simulator script |
|----------|-------------|-------------------|
| 1        | `config.yaml`        | `SF_scenario1.py`  |
| 2        | `config_S2.yaml`     | `SFE_seasonal.py`  |
| 3        | `config_block.yaml`  | `SFE_regime.py`    |

Key knobs inside the config: `N` (nodes), `T` (time points), `simR` / `latentD` (embedding dimension), `L_out` / `Q_in` (community counts), `target_density`, `epochs`, `lr_alpha`/`lr_beta`, and the `lambda_*` penalty weights. The four `lambda_*alpha` / `lambda_*beta` knobs.

## Running the pipeline

A single repetition runs the simulator, the three baselines, and the analysis script:

```bat
runall_S1.bat        :: or runall_S2.bat / runall_S3.bat
```

equivalent to

```bat
python SF_scenario1.py    --config config.yaml
python LINE.py            --config config.yaml
python deepwalk_dynamic.py --config config.yaml
python dynnode2vec_dynamic.py --config config.yaml
python simanalysis.py     --config config.yaml
```

The full Monte Carlo loop is driven by **`reps.py`**, which calls the same scripts `R` times in sequence. To run it:

```bat
python reps.py
```

## Changing the number of repetitions

The rep count is **hardcoded** in `reps.py` (top of the file):

```python
R = 20                  # number of repetitions
```

- For a quick smoke test, set `R = 2` or `R = 5`.
- For the manuscript-grade result, set `R = 100`.



## Outputs

`simanalysis.py` writes one CSV per scenario:

```
Simulation/<grid>/Scenario<n>/results/<grid_lower>_results_S<n>.csv
```

Each row contains `Method, AUC, NMI_out, NMI_in, scenario, rep`. The CSV is opened in **append mode** — repeated invocations of `reps.py` (or `runall_S*.bat`) accumulate rows; delete the `results/` folder before a clean re-run.


Python 3.10+ with: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `networkx`, `gensim`, `torch`, `tqdm`, `pyyaml`.

GPU is optional. Set `cpu: true` in the relevant config to force CPU execution.
