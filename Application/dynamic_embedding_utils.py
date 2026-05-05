
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.interpolate import BSpline


def build_bspline_basis(times, degree=3, n_internal_knots=8, extrapolate_mode='constant'):
    """
    Build B-spline basis matrix evaluated at given times.

    Parameters
    ----------
    times : array-like
        Time points to evaluate the basis at
    degree : int
        B-spline degree (default 3 = cubic)
    n_internal_knots : int
        Number of internal knots
    extrapolate_mode : str
        How to handle times outside [t_min, t_max]:
        - 'constant': Use boundary values (recommended for forecasting)
        - 'linear': Linear extrapolation based on boundary derivative
        - 'none': Return 0 outside range (original behavior, causes collapse)

    Returns
    -------
    Phi : ndarray (T, K)
        Basis matrix where K = n_internal_knots + degree + 1
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1:
        raise ValueError("times must be a 1D array")
    t_min, t_max = times.min(), times.max()
    tau = np.zeros_like(times) if t_max == t_min else (times - t_min) / (t_max - t_min)
    internal = np.linspace(0, 1, n_internal_knots + 2)[1:-1] if n_internal_knots > 0 else np.array([])
    knots = np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])
    n_basis = len(knots) - degree - 1
    Phi = np.empty((len(tau), n_basis), dtype=float)


    if extrapolate_mode == 'constant':
        extrap = True                                                       
    elif extrapolate_mode == 'linear':
        extrap = True
    else:
        extrap = False

    for j in range(n_basis):
        coefs = np.zeros(n_basis); coefs[j] = 1.0
        basis_j = BSpline(knots, coefs, degree, extrapolate=extrap)
        Phi[:, j] = basis_j(tau)

    Phi = np.nan_to_num(Phi)
    return Phi


def build_bspline_basis_extended(train_times, eval_times, degree=3, n_internal_knots=8):
    """
    Build B-spline basis with knots fitted on train_times but evaluated on eval_times.

    This properly handles extrapolation by:
    1. Fitting knots based on training time range
    2. Evaluating at any time points (including future/test times)
    3. Using constant extrapolation at boundaries

    Parameters
    ----------
    train_times : array-like
        Times used for training (defines knot range)
    eval_times : array-like
        Times to evaluate the basis at (can extend beyond train_times)

    Returns
    -------
    Phi : ndarray (len(eval_times), K)
    """
    train_times = np.asarray(train_times, dtype=float)
    eval_times = np.asarray(eval_times, dtype=float)

    t_min, t_max = train_times.min(), train_times.max()


    if t_max == t_min:
        tau = np.zeros_like(eval_times)
    else:
        tau = (eval_times - t_min) / (t_max - t_min)


    internal = np.linspace(0, 1, n_internal_knots + 2)[1:-1] if n_internal_knots > 0 else np.array([])
    knots = np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])
    n_basis = len(knots) - degree - 1

    Phi = np.empty((len(tau), n_basis), dtype=float)
    for j in range(n_basis):
        coefs = np.zeros(n_basis); coefs[j] = 1.0

        basis_j = BSpline(knots, coefs, degree, extrapolate=True)
        Phi[:, j] = basis_j(tau)

    Phi = np.nan_to_num(Phi)
    return Phi


def build_bspline_basis_for_forecasting(all_times, train_idx, degree=3, n_internal_knots=8):
    """
    Build B-spline basis specifically designed for temporal forecasting.

    Key insight: Standard B-spline normalization causes basis functions at test times
    to use coefficients that were never trained. This function places knots based on
    TRAINING times only, ensuring all test times use trained basis functions.

    Parameters
    ----------
    all_times : array-like
        All time points (train + test)
    train_idx : array-like
        Indices of training times
    degree : int
        B-spline degree
    n_internal_knots : int
        Number of internal knots

    Returns
    -------
    Phi : ndarray (len(all_times), K)
        Basis matrix that clamps extrapolation at training boundary
    """
    all_times = np.asarray(all_times, dtype=float)
    train_idx = np.asarray(train_idx, dtype=int)
    train_times = all_times[train_idx]

    t_min = train_times.min()
    t_max = train_times.max()


    if t_max == t_min:
        tau = np.zeros_like(all_times)
    else:
        tau = (all_times - t_min) / (t_max - t_min)

        tau = np.clip(tau, 0.0, 1.0)


    internal = np.linspace(0, 1, n_internal_knots + 2)[1:-1] if n_internal_knots > 0 else np.array([])
    knots = np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])
    n_basis = len(knots) - degree - 1

    Phi = np.empty((len(tau), n_basis), dtype=float)
    for j in range(n_basis):
        coefs = np.zeros(n_basis); coefs[j] = 1.0
        basis_j = BSpline(knots, coefs, degree, extrapolate=True)
        Phi[:, j] = basis_j(tau)

    Phi = np.nan_to_num(Phi)
    return Phi


def build_bspline_basis_full_range(all_times, degree=3, n_internal_knots=8):
    """
    Build B-spline basis with knots spanning the FULL time range (train + test).

    This ensures all basis functions are active somewhere in the data, but requires
    that test times are known at training time.

    Parameters
    ----------
    all_times : array-like
        All time points (train + test)

    Returns
    -------
    Phi : ndarray (len(all_times), K)
    """
    all_times = np.asarray(all_times, dtype=float)
    t_min, t_max = all_times.min(), all_times.max()

    tau = np.zeros_like(all_times) if t_max == t_min else (all_times - t_min) / (t_max - t_min)

    internal = np.linspace(0, 1, n_internal_knots + 2)[1:-1] if n_internal_knots > 0 else np.array([])
    knots = np.concatenate([np.zeros(degree + 1), internal, np.ones(degree + 1)])
    n_basis = len(knots) - degree - 1

    Phi = np.empty((len(tau), n_basis), dtype=float)
    for j in range(n_basis):
        coefs = np.zeros(n_basis); coefs[j] = 1.0
        basis_j = BSpline(knots, coefs, degree, extrapolate=True)
        Phi[:, j] = basis_j(tau)

    Phi = np.nan_to_num(Phi)
    return Phi


def basis_norm_gram(Phi, weights=None):
    """G = ∫ phi(t) phi(t)^T dt  ≈  Φ^T W Φ (discrete).

    Phi : (T, K)
    weights : (T,) or (T,1) optional nonnegative weights summing to 1 (if None, uniform).
    Returns G : (K, K)
    """
    T = Phi.shape[0]
    if weights is None:
        W = np.ones((T, 1), dtype=float) / max(T, 1)
    else:
        w = np.asarray(weights, dtype=float).reshape(T, 1)
        s = np.sum(w)
        W = w / (s if s != 0 else 1.0)
    return Phi.T @ (W * Phi)

def _second_diff_operator(tau):
    """Build non-uniform second-derivative finite-difference operator D2.

    tau : (T,) rescaled grid in [0,1]
    Returns D2 : ((T-2) x T), and evaluation weights w_ddot : (T-2,)
    For interior i=1..T-2 (0-based), approximates f''(tau_i) with:
        f''(tau_i) ≈  2/(h_{i-1}+h_i) * ( (f_{i+1}-f_i)/h_i - (f_i - f_{i-1})/h_{i-1} )
    where h_{i-1} = tau_i - tau_{i-1}, h_i = tau_{i+1} - tau_i.

    We choose weights w_ddot_i ≈ 0.5*(h_{i-1}+h_i) to approximate ∫(f'')^2 dt.
    """
    T = tau.shape[0]
    if T < 3:
        return np.zeros((0, T), dtype=float), np.zeros((0,), dtype=float)
    D2 = np.zeros((T - 2, T), dtype=float)
    w = np.zeros((T - 2,), dtype=float)
    for i in range(1, T - 1):
        h_prev = max(tau[i] - tau[i - 1], 1e-12)
        h_next = max(tau[i + 1] - tau[i], 1e-12)
        a =  2.0 / (h_prev * (h_prev + h_next))
        b = -2.0 / (h_prev * h_next)
        c =  2.0 / (h_next * (h_prev + h_next))

        D2[i - 1, i - 1] = a
        D2[i - 1, i    ] = b
        D2[i - 1, i + 1] = c
        w[i - 1] = 0.5 * (h_prev + h_next)

    s = np.sum(w)
    if s > 0:
        w = w / s
    return D2, w

def basis_roughness_gram(times, Phi):
    """R = ∫ (phi''(t))(phi''(t))^T dt  ≈  Φ^T D2^T W D2 Φ.

    times : (T,) original time grid (not necessarily uniform)
    Phi   : (T, K) basis evaluations at times
    Returns R : (K, K)
    """
    times = np.asarray(times, dtype=float).reshape(-1)
    t_min, t_max = times.min(), times.max()
    tau = np.zeros_like(times) if t_max == t_min else (times - t_min) / (t_max - t_min)
    D2, w_ddot = _second_diff_operator(tau)                     
    if D2.shape[0] == 0:
        return np.zeros((Phi.shape[1], Phi.shape[1]), dtype=float)
    Wd = np.diag(w_ddot)

    Phi_dd = D2 @ Phi
    return Phi_dd.T @ Wd @ Phi_dd


class DynamicBilinearModel(nn.Module):
    """Dynamic sender & receiver embeddings with time-basis expansions.

    alpha_i(t) = Gamma_alpha[i] @ Phi_alpha(t),   Gamma_alpha: (N, R, K_alpha)
    beta_j(t)  = Gamma_beta[j]  @ Phi_beta(t),    Gamma_beta : (N, R, K_beta)

    Optional time-varying cluster centers in coefficient space:
        C_alpha[ell] in R^{R x K_alpha}, ell=1..L (L>=1)
        C_beta[q]    in R^{R x K_beta},  q=1..Q   (Q>=1)

    Penalties:
      - Cluster pull on coefficients
      - Function-space norm via Gram G_* (identifiability / shrinkage)
      - Function-space roughness via Gram R_* (smoothness)
      - Center separation in function-space (hinge with margin)

    All clustering terms vanish automatically when L=1 or Q=1.
    """

    def __init__(self, num_nodes, latentD, K_alpha, K_beta,
                 L_senders=1, Q_receivers=1,
                 diag_zero=True,
                 pos_weight=None):
        super().__init__()
        self.N = num_nodes
        self.R = latentD
        self.K_alpha = K_alpha
        self.K_beta = K_beta
        self.L = max(1, L_senders)
        self.Q = max(1, Q_receivers)
        self.diag_zero = diag_zero


        self.Gamma_alpha = nn.Parameter(torch.empty(num_nodes, latentD, K_alpha))
        self.Gamma_beta  = nn.Parameter(torch.empty(num_nodes, latentD, K_beta))


        self.C_alpha = nn.Parameter(torch.empty(self.L, latentD, K_alpha))
        self.C_beta  = nn.Parameter(torch.empty(self.Q, latentD, K_beta))


        self.register_buffer("pos_weight", None)
        if pos_weight is not None:
            self.pos_weight = torch.as_tensor(float(pos_weight))


        self.register_buffer("G_alpha", None)                      
        self.register_buffer("G_beta",  None)                     
        self.register_buffer("R_alpha", None)                                
        self.register_buffer("R_beta",  None)                               


        self.register_buffer("z_alpha", torch.zeros(num_nodes, dtype=torch.long))
        self.register_buffer("z_beta",  torch.zeros(num_nodes, dtype=torch.long))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Gamma_alpha)
        nn.init.xavier_uniform_(self.Gamma_beta)
        nn.init.xavier_uniform_(self.C_alpha)
        nn.init.xavier_uniform_(self.C_beta)


    def set_basis_mats(self, G_alpha=None, G_beta=None, R_alpha=None, R_beta=None):
        if G_alpha is not None: self.G_alpha = G_alpha
        if G_beta  is not None: self.G_beta  = G_beta
        if R_alpha is not None: self.R_alpha = R_alpha
        if R_beta  is not None: self.R_beta  = R_beta


    def compute_alpha_all(self, Phi_alpha, detach=False):
        Gamma_alpha = self.Gamma_alpha.detach() if detach else self.Gamma_alpha
        return torch.einsum("nrk,tk->tnr", Gamma_alpha, Phi_alpha)

    def compute_beta_all(self, Phi_beta, detach=False):
        Gamma_beta = self.Gamma_beta.detach() if detach else self.Gamma_beta
        return torch.einsum("nrk,tk->tnr", Gamma_beta, Phi_beta)


    def _bce(self, logits, targets):
        if self.pos_weight is not None:
            return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
        else:
            return F.binary_cross_entropy_with_logits(logits, targets)


    def forward(self, Phi_alpha, Phi_beta):
        alpha_all = self.compute_alpha_all(Phi_alpha, detach=False)
        beta_all  = self.compute_beta_all(Phi_beta,  detach=False)
        logits = torch.einsum("tnr,tmr->tnm", alpha_all, beta_all)
        if self.diag_zero:
            eye = torch.eye(self.N, device=logits.device, dtype=torch.bool)
            logits[:, eye] = -1e9
        return logits

    def full_loss(self, Phi_alpha, Phi_beta, Y, mask=None):
        logits = self.forward(Phi_alpha, Phi_beta)
        if mask is None:
            mask = torch.ones_like(Y, dtype=torch.bool)
            if self.diag_zero:
                eye = torch.eye(self.N, device=Y.device, dtype=torch.bool)
                mask[:, eye] = False
        else:
            mask = mask.bool()
        logits_flat = logits[mask]
        Y_flat = Y[mask].float()
        return self._bce(logits_flat, Y_flat)


    def cluster_pull_alpha(self):
        if self.L <= 1:
            return self.Gamma_alpha.new_zeros(())
        diffs = self.Gamma_alpha - self.C_alpha[self.z_alpha]
        return (diffs * diffs).sum()

    def cluster_pull_beta(self):
        if self.Q <= 1:
            return self.Gamma_beta.new_zeros(())
        diffs = self.Gamma_beta - self.C_beta[self.z_beta]
        return (diffs * diffs).sum()

    def functional_norm_alpha(self):
        if self.G_alpha is None:
            return self.Gamma_alpha.new_zeros(())
        GA = self.Gamma_alpha.view(-1, self.K_alpha)
        return torch.einsum("nk,kl,nl->n", GA, self.G_alpha, GA).sum()

    def functional_norm_beta(self):
        if self.G_beta is None:
            return self.Gamma_beta.new_zeros(())
        GB = self.Gamma_beta.view(-1, self.K_beta)
        return torch.einsum("nk,kl,nl->n", GB, self.G_beta, GB).sum()

    def functional_roughness_alpha(self):
        if self.R_alpha is None:
            return self.Gamma_alpha.new_zeros(())
        GA = self.Gamma_alpha.view(-1, self.K_alpha)
        return torch.einsum("nk,kl,nl->n", GA, self.R_alpha, GA).sum()

    def functional_roughness_beta(self):
        if self.R_beta is None:
            return self.Gamma_beta.new_zeros(())
        GB = self.Gamma_beta.view(-1, self.K_beta)
        return torch.einsum("nk,kl,nl->n", GB, self.R_beta, GB).sum()


    def center_separation_hinge_function_space_alpha(self, margin=1.0, eps=1e-8):
        if self.L <= 1 or self.G_alpha is None:
            return self.C_alpha.new_zeros(())
        L = self.L; G = self.G_alpha
        loss = self.C_alpha.new_zeros(())
        for a in range(L):
            Ca = self.C_alpha[a]
            for b in range(a+1, L):
                diff = Ca - self.C_alpha[b]          
                d2 = torch.einsum("rk,kl,rl->", diff, G, diff)
                d = torch.sqrt(d2 + eps)
                loss = loss + F.relu(margin - d).pow(2)
        return loss

    def center_separation_hinge_function_space_beta(self, margin=1.0, eps=1e-8):
        if self.Q <= 1 or self.G_beta is None:
            return self.C_beta.new_zeros(())
        Q = self.Q; G = self.G_beta
        loss = self.C_beta.new_zeros(())
        for a in range(Q):
            Ca = self.C_beta[a]
            for b in range(a+1, Q):
                diff = Ca - self.C_beta[b]
                d2 = torch.einsum("rk,kl,rl->", diff, G, diff)
                d = torch.sqrt(d2 + eps)
                loss = loss + F.relu(margin - d).pow(2)
        return loss


    @torch.no_grad()
    def update_alpha_assignments(self, batch_size=None):
        if self.L <= 1:
            self.z_alpha.zero_()
            return
        N = self.N
        B = 64 if not batch_size or batch_size <= 0 or batch_size > N else batch_size
        z_parts = []
        for start in range(0, N, B):
            end = min(start + B, N)
            G = self.Gamma_alpha[start:end]             
            diffs = G.unsqueeze(1) - self.C_alpha.unsqueeze(0)                
            dists = (diffs * diffs).sum(dim=(2,3))                      
            z_parts.append(torch.argmin(dists, dim=1))
        self.z_alpha = torch.cat(z_parts, dim=0)

    @torch.no_grad()
    def update_beta_assignments(self, batch_size=None):
        if self.Q <= 1:
            self.z_beta.zero_()
            return
        N = self.N
        B = 64 if not batch_size or batch_size <= 0 or batch_size > N else batch_size
        z_parts = []
        for start in range(0, N, B):
            end = min(start + B, N)
            G = self.Gamma_beta[start:end]             
            diffs = G.unsqueeze(1) - self.C_beta.unsqueeze(0)                
            dists = (diffs * diffs).sum(dim=(2,3))                      
            z_parts.append(torch.argmin(dists, dim=1))
        self.z_beta = torch.cat(z_parts, dim=0)

    @torch.no_grad()
    def recompute_centers(self):

        if self.L > 1:
            for ell in range(self.L):
                idx = (self.z_alpha == ell).nonzero(as_tuple=False).flatten()
                if idx.numel() > 0:
                    self.C_alpha[ell].copy_(self.Gamma_alpha[idx].mean(dim=0))
        if self.Q > 1:
            for q in range(self.Q):
                idx = (self.z_beta == q).nonzero(as_tuple=False).flatten()
                if idx.numel() > 0:
                    self.C_beta[q].copy_(self.Gamma_beta[idx].mean(dim=0))


    def alpha_block_loss(self, Phi_alpha, Phi_beta, Y,
                         batch_size=None,
                         lam_cluster_alpha=0.0,
                         lam_norm_alpha=0.0,
                         lam_rough_alpha=0.0,
                         lam_sep_alpha=0.0,
                         sep_margin=1.0):
        lam_cluster_alpha = float(lam_cluster_alpha)
        lam_norm_alpha = float(lam_norm_alpha)
        lam_rough_alpha = float(lam_rough_alpha)
        lam_sep_alpha = float(lam_sep_alpha)
        sep_margin = float(sep_margin)

        T, _ = Phi_alpha.shape
        Tb, _ = Phi_beta.shape
        if T != Tb:
            raise ValueError("Phi_alpha and Phi_beta must have same T")
        N = self.N
        B = 1 if (not batch_size or batch_size <= 0 or batch_size > N) else batch_size
        beta_all = self.compute_beta_all(Phi_beta, detach=True)             

        total_loss = 0.0
        num_batches = 0

        for start in range(0, N, B):
            end = min(start + B, N)
            idx = torch.arange(start, end, device=Y.device)

            Gamma_alpha_I = self.Gamma_alpha[idx]                                  
            alpha_I = torch.einsum("irk,tk->tir", Gamma_alpha_I, Phi_alpha)             
            logits_I = torch.einsum("tir,tnr->tin", alpha_I, beta_all)                  

            if self.diag_zero:
                for b, i in enumerate(idx):
                    logits_I[:, b, i] = -1e9

            Y_I = Y[:, idx, :].float()
            mask_I = torch.ones_like(Y_I, dtype=torch.bool)
            if self.diag_zero:
                for b, i in enumerate(idx):
                    mask_I[:, b, i] = False

            bce = self._bce(logits_I[mask_I], Y_I[mask_I])


            pen_clust = 0.0
            if lam_cluster_alpha != 0.0 and self.L > 1:
                diffs = Gamma_alpha_I - self.C_alpha[self.z_alpha[idx]]
                pen_clust = (diffs * diffs).sum()

            pen_norm = 0.0
            if lam_norm_alpha != 0.0 and self.G_alpha is not None:
                GA = Gamma_alpha_I.view(-1, self.K_alpha)
                pen_norm = torch.einsum("nk,kl,nl->n", GA, self.G_alpha, GA).sum()

            pen_rough = 0.0
            if lam_rough_alpha != 0.0 and self.R_alpha is not None:
                GA = Gamma_alpha_I.view(-1, self.K_alpha)
                pen_rough = torch.einsum("nk,kl,nl->n", GA, self.R_alpha, GA).sum()

            pen_sep = 0.0
            if lam_sep_alpha != 0.0 and self.L > 1 and self.G_alpha is not None:
                pen_sep = self.center_separation_hinge_function_space_alpha(margin=sep_margin)

            batch_loss = (
                                bce
                                + lam_norm_alpha   * pen_norm
                                + lam_rough_alpha  * pen_rough
                                + lam_cluster_alpha* pen_clust
                                + lam_sep_alpha    * pen_sep
                            )
            total_loss = total_loss + batch_loss
            num_batches += 1

        return total_loss / max(1, num_batches)

    def beta_block_loss(self, Phi_alpha, Phi_beta, Y,
                        batch_size=None,
                        lam_cluster_beta=0.0,
                        lam_norm_beta=0.0,
                        lam_rough_beta=0.0,
                        lam_sep_beta=0.0,
                        sep_margin=1.0):
        lam_cluster_beta = float(lam_cluster_beta)
        lam_norm_beta = float(lam_norm_beta)
        lam_rough_beta = float(lam_rough_beta)
        lam_sep_beta = float(lam_sep_beta)
        sep_margin = float(sep_margin)
        T, _ = Phi_alpha.shape
        Tb, _ = Phi_beta.shape
        if T != Tb:
            raise ValueError("Phi_alpha and Phi_beta must have same T")
        N = self.N
        B = 1 if (not batch_size or batch_size <= 0 or batch_size > N) else batch_size
        alpha_all = self.compute_alpha_all(Phi_alpha, detach=True)             

        total_loss = 0.0
        num_batches = 0

        for start in range(0, N, B):
            end = min(start + B, N)
            idx = torch.arange(start, end, device=Y.device)

            Gamma_beta_J = self.Gamma_beta[idx]                                 
            beta_J = torch.einsum("jrk,tk->tjr", Gamma_beta_J, Phi_beta)                
            logits_J = torch.einsum("tnr,tbr->tnb", alpha_all, beta_J)                  

            if self.diag_zero:
                for b, j in enumerate(idx):
                    logits_J[:, j, b] = -1e9

            Y_J = Y[:, :, idx].float()
            mask_J = torch.ones_like(Y_J, dtype=torch.bool)
            if self.diag_zero:
                for b, j in enumerate(idx):
                    mask_J[:, j, b] = False

            bce = self._bce(logits_J[mask_J], Y_J[mask_J])

            pen_clust = 0.0
            if lam_cluster_beta != 0.0 and self.Q > 1:
                diffs = Gamma_beta_J - self.C_beta[self.z_beta[idx]]
                pen_clust = (diffs * diffs).sum()

            pen_norm = 0.0
            if lam_norm_beta != 0.0 and self.G_beta is not None:
                GB = Gamma_beta_J.view(-1, self.K_beta)
                pen_norm = torch.einsum("nk,kl,nl->n", GB, self.G_beta, GB).sum()

            pen_rough = 0.0
            if lam_rough_beta != 0.0 and self.R_beta is not None:
                GB = Gamma_beta_J.view(-1, self.K_beta)
                pen_rough = torch.einsum("nk,kl,nl->n", GB, self.R_beta, GB).sum()

            pen_sep = 0.0
            if lam_sep_beta != 0.0 and self.Q > 1 and self.G_beta is not None:
                pen_sep = self.center_separation_hinge_function_space_beta(margin=sep_margin)

            batch_loss = (bce
                                + lam_cluster_beta * pen_clust
                                + lam_norm_beta    * pen_norm
                                + lam_rough_beta   * pen_rough
                                + lam_sep_beta     * pen_sep
                            )
            total_loss = total_loss + batch_loss
            num_batches += 1

        return total_loss / max(1, num_batches)
