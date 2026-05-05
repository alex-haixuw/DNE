import argparse
import numpy as np
import torch
import yaml
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

#from simulate_dynamic_network import simulate_dynamic_network
from generate_dyn_adj_density import simulate_dynamic_network_seasonal

# Try to import B-spline basis; fall back to polynomial if needed
from dynamic_embedding_utils import (build_bspline_basis,
    basis_norm_gram, basis_roughness_gram,
    DynamicBilinearModel
)
try:
    from dynamic_embedding_utils import build_bspline_basis as build_time_basis
except ImportError:
    from dynamic_embedding_utils import build_polynomial_basis as build_time_basis

from dneutils import *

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


def train_test_split_idx(times, tps_training_portion, rng=None):
    """
    Return integer indices for train/test split.
    Ensures endpoints included in train.
    """
    if rng is None:
        rng = np.random.default_rng()

    times = np.asarray(times)
    n_total = len(times)
    if n_total <= 1:
        train_idx = np.arange(n_total, dtype=int)
        test_idx = np.array([], dtype=int)
        return train_idx, test_idx

    n_train = min(n_total, max(2, int(np.floor(n_total * tps_training_portion))))
    core = np.arange(1, n_total - 1, dtype=int)
    n_extra = max(0, n_train - 2)

    chosen = rng.choice(core, size=n_extra, replace=False) if n_extra > 0 else np.array([], dtype=int)
    train_idx = np.sort(np.concatenate(([0, n_total - 1], chosen))).astype(int)
    test_idx = np.setdiff1d(np.arange(n_total, dtype=int), train_idx)

    return train_idx, np.sort(test_idx)

def main():
    
    cfg = load_config()
    
    #Setting up arguments from config
    simR = cfg.get('simR', 5)
    simD = cfg.get('simD', 2)
    N = cfg.get('N', 100)
    T = cfg.get('T', 50)
    time_points_file = cfg.get('time_points_file', None)
    L_out = cfg.get('L_out', 4)
    Q_in = cfg.get('Q_in', 3)
    target_density = cfg.get('target_density', 0.05)
    
    cpu = cfg.get('cpu', False)
    
    directed = cfg.get('directed', True)
    # Setting up device
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    print(f"Using device: {device}")

    # ----- 1. Simulate data -----
    if time_points_file:
        time_points = np.load(time_points_file)
    else:
        time_points = None  

    seasonal_alpha = cfg.get('seasonal_alpha', True)    
    seasonal_beta = cfg.get('seasonal_beta', True)
    seasonal_dimension_alpha = cfg.get('seasonal_dimension_alpha', [0,1,2,3,4])
    seasonal_dimension_beta = cfg.get('seasonal_dimension_beta', [0,1,2])
    seasonal_amp_alpha = cfg.get('seasonal_amp_alpha', 0.5)
    seasonal_amp_beta = cfg.get('seasonal_amp_beta', 0.5)
    seasonal_freq_alpha = cfg.get('seasonal_freq_alpha', 3.0)
    seasonal_freq_beta = cfg.get('seasonal_freq_beta', 2.0)
    
    Y_np, times, z_alpha_true,z_beta_true,alpha_centers_true,beta_centers_true,alpha_true,beta_true = simulate_dynamic_network_seasonal(
        R = simR,
        D = simD,  # degree for time basis in sim
        T= T,
        M = N,
        Lg = L_out,
        Lb = Q_in,
        directed=directed,
        time_type='uniform',
        custom_times = time_points,
        density = target_density,
        season_in_alpha=seasonal_alpha,
        season_in_beta=seasonal_beta,
        seasonal_dims_alpha=seasonal_dimension_alpha,
        seasonal_dims_beta=seasonal_dimension_beta,
        season_amp_alpha=seasonal_amp_alpha,
        season_amp_beta=seasonal_amp_beta,
        season_freq_alpha=seasonal_freq_alpha,
        season_freq_beta=seasonal_freq_beta)

   
    T, N, N2 = Y_np.shape
    print(f"Simulated data shape: Y_np {Y_np.shape}, times {times.shape}")
    #Potential save here, if needed
    np.save('simulated_adj_matrices_S2.npy', Y_np)
    np.save('simulated_time_points_S2.npy', times)
    np.save('simulated_sender_clusters_S2.npy', z_alpha_true)
    np.save('simulated_receiver_clusters_S2.npy', z_beta_true)
    
    

    tps_training_portion = cfg.get('tps_training_portion', 0.8)
    
    rng = np.random.default_rng(123)  # or cfg seed
    train_idx, test_idx = train_test_split_idx(times, tps_training_portion, rng=rng)

    train_times = times[train_idx]
    test_times  = times[test_idx]


    np.save("simulated_train_time_points_S2.npy", train_times)
    np.save("simulated_test_time_points_S2.npy", test_times)
    
    
    ###############
    #Basis set up 
    ###############
    deg_alpha = cfg.get('deg_alpha', 3)
    knots_alpha = cfg.get('knots_alpha', 8)
    deg_beta = cfg.get('deg_beta', 3)
    knots_beta = cfg.get('knots_beta', 8)
    
    # One basis for alpha, one for beta (can choose different degrees/knots if desired)
    Phi_a_np = build_time_basis(times, degree=deg_alpha, n_internal_knots=knots_alpha) \
               if "n_internal_knots" in build_time_basis.__code__.co_varnames \
               else build_time_basis(times, deg_alpha)

    Phi_b_np = build_time_basis(times, degree=deg_beta, n_internal_knots=knots_beta) \
               if "n_internal_knots" in build_time_basis.__code__.co_varnames \
                else build_time_basis(times, deg_beta)
                
    # Slice basis and adjacency to TRAIN times for fitting
    Phi_a_train_np = Phi_a_np[train_idx]
    Phi_b_train_np = Phi_b_np[train_idx]
    Y_train_np = Y_np[train_idx]

    K_alpha = Phi_a_np.shape[1]
    K_beta = Phi_b_np.shape[1]

    Phi_a = torch.from_numpy(Phi_a_train_np).float().to(device)
    Phi_b = torch.from_numpy(Phi_b_train_np).float().to(device)
    Y = torch.from_numpy(Y_train_np).to(device)
    
    
    # Calculate norm and roughness Gram matrices
    G_alpha_np = basis_norm_gram(Phi_a_np)                  # ∫ phi
    G_beta_np  = basis_norm_gram(Phi_b_np)
    R_alpha_np = basis_roughness_gram(times, Phi_a_np)      # ∫ phi'' (phi'')^T
    R_beta_np  = basis_roughness_gram(times, Phi_b_np)
    
    G_alpha = torch.from_numpy(G_alpha_np).float().to(device)
    G_beta  = torch.from_numpy(G_beta_np ).float().to(device)
    R_alpha = torch.from_numpy(R_alpha_np).float().to(device)
    R_beta  = torch.from_numpy(R_beta_np ).float().to(device)
    

    #########
    # Initialize model and optimizers
    #########
    
    latentD = cfg.get('latentD', 6)
    K_alpha = cfg.get('K_alpha', 9)
    K_beta = cfg.get('K_beta', 9)
    L_senders  = cfg.get('L_senders', 4)
    Q_receivers   = cfg.get('Q_receivers', 3)
    diag_zero = cfg.get('diag_zero', True)
    pos_weight = cfg.get('pos_weight', None)
    
    model = DynamicBilinearModel(
        num_nodes=N,
        latentD=latentD,
        K_alpha=K_alpha,
        K_beta=K_beta,
        L_senders=L_senders,
        Q_receivers=Q_receivers,
        diag_zero=diag_zero,
        pos_weight=pos_weight,
    ).to(device)


    model.set_basis_mats(G_alpha=G_alpha, G_beta=G_beta, R_alpha=R_alpha, R_beta=R_beta)
    
    
    lr_alpha = cfg.get('lr_alpha', 0.01)
    lr_beta = cfg.get('lr_beta', 0.01)
    
    # Optimizers (decay only on Gamma by default)
    opt_alpha = torch.optim.AdamW([
        {"params": [model.Gamma_alpha] },
        {"params": [model.C_alpha]},
    ], lr=lr_alpha)

    opt_beta = torch.optim.AdamW([
        {"params": [model.Gamma_beta]},
        {"params": [model.C_beta]},
    ], lr=lr_beta)


    ###############
    #Training setup
    ###############
    
    
    
    
    #Initialize assignments/centers (safe when L=1/Q=1)
    
    with torch.no_grad():
        model.z_alpha = torch.randint(low=0, high=model.L, size=(N,), device=device)
        model.z_beta  = torch.randint(low=0, high=model.Q, size=(N,), device=device)
        model.recompute_centers()

    
    
    epochs = cfg.get('epochs', 500)
    alpha_batch = cfg.get('alpha_batch', 10)
    beta_batch = cfg.get('beta_batch', 10)
    lambda_norm_alpha = cfg.get('lambda_norm_alpha', 0.0)
    lambda_norm_beta = cfg.get('lambda_norm_beta', 0.0)
    lambda_rough_alpha = cfg.get('lambda_rough_alpha', 0.0)
    lambda_rough_beta = cfg.get('lambda_rough_beta', 0.0)
    lambda_cluster_alpha = cfg.get('lambda_cluster_alpha', 0.0)
    lambda_cluster_beta = cfg.get('lambda_cluster_beta', 0.0)
    alpha_sep_margin = cfg.get('alpha_sep_margin', 0.0)
    beta_sep_margin = cfg.get('beta_sep_margin', 0.0)
    
    
    
    
    model.train()
    for epoch in range(1, epochs + 1):

        # Update alpha (senders) given current beta
        opt_alpha.zero_grad()
        loss_alpha = model.alpha_block_loss(
            Phi_a, Phi_b, Y,
            batch_size=alpha_batch,
            lam_cluster_alpha=lambda_cluster_alpha,
            lam_norm_alpha=lambda_norm_alpha,
            lam_rough_alpha=lambda_rough_alpha,
            sep_margin=alpha_sep_margin
        )
        loss_alpha.backward()
        opt_alpha.step()

        # Update beta (receivers) given updated alpha
        opt_beta.zero_grad()
        loss_beta = model.beta_block_loss(
            Phi_a, Phi_b, Y,
            batch_size=beta_batch,
            lam_cluster_beta=lambda_cluster_beta,
            lam_norm_beta=lambda_norm_beta,
            lam_rough_beta=lambda_rough_beta,
            sep_margin=beta_sep_margin
        )
        loss_beta.backward()
        opt_beta.step()


        # Hard E-step (no effect when L=1/Q=1)
        with torch.no_grad():
            model.update_alpha_assignments(batch_size=256)
            model.update_beta_assignments(batch_size=256)
            model.recompute_centers()
            
            
        print_every = cfg.get('print_every', 50)
        if epoch % print_every == 0 or epoch == 1:
            with torch.no_grad():
                # Full loss on train slice only (avoid huge tensors if large)
                try:
                    full_train_loss = model.full_loss(Phi_a, Phi_b, Y)
                    full_train_val = float(full_train_loss.item())
                except RuntimeError:
                    full_train_val = float("nan")

            print(
                f"Epoch {epoch:04d} | "
                f"alpha_loss={loss_alpha.item():.4f} | "
                f"beta_loss={loss_beta.item():.4f} | "
                f"train_full_loss={full_train_val:.4f}"
            )

       #Save estimated model components and parameters 
    np.save('estimated_sender_clusters_S2.npy', model.z_alpha.detach().cpu().numpy())
    np.save('estimated_receiver_clusters_S2.npy', model.z_beta.detach().cpu().numpy())
    np.save('estimated_C_alpha_S2.npy', model.C_alpha.detach().cpu().numpy())
    np.save('estimated_C_beta_S2.npy', model.C_beta.detach().cpu().numpy())
    np.save('estimated_Gamma_alpha_S2.npy', model.Gamma_alpha.detach().cpu().numpy())
    np.save('estimated_Gamma_beta_S2.npy', model.Gamma_beta.detach().cpu().numpy()) 
    
    estimated_alpha_t = model.Gamma_alpha.detach().cpu().numpy() @ Phi_a_np.T  # (N, T)
    estimated_beta_t  = model.Gamma_beta.detach().cpu().numpy()  @ Phi_b_np.T  # (N, T)
    np.save('estimated_alpha_time_S2.npy', np.transpose(estimated_alpha_t,(2,0,1))) 
    np.save('estimated_beta_time_S2.npy', np.transpose(estimated_beta_t,(2,0,1)))



if __name__ == "__main__":
    main()

