import numpy as np
from scipy.special import expit, logit
from scipy.interpolate import BSpline

def build_bspline_basis(times, degree=3, n_internal_knots=8):
    """
    Build a clamped B-spline basis on rescaled time in [0, 1].

    Parameters
    ----------
    times : array-like of shape (T,)
        Observation times.
    degree : int, default=3
        Spline degree (3 = cubic).
    n_internal_knots : int, default=8
        Number of internal knots (excluding boundary knots).

    Returns
    -------
    Phi : ndarray of shape (T, K)
        B-spline basis matrix evaluated at each time.
        K = n_internal_knots + degree + 1.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1:
        raise ValueError("times must be a 1D array")

    t_min, t_max = times.min(), times.max()
    if t_max == t_min:
        # degenerate case
        tau = np.zeros_like(times)
    else:
        tau = (times - t_min) / (t_max - t_min)

    # Internal knots in (0,1)
    if n_internal_knots > 0:
        internal = np.linspace(0, 1, n_internal_knots + 2)[1:-1]
    else:
        internal = np.array([])

    # Clamped knot vector with boundary knots repeated degree+1 times
    knots = np.concatenate([
        np.zeros(degree + 1),
        internal,
        np.ones(degree + 1),
    ])

    # Number of basis functions
    n_basis = len(knots) - degree - 1

    Phi = np.empty((len(tau), n_basis), dtype=float)
    # Construct each basis as a unit vector coefficient spline
    for j in range(n_basis):
        coefs = np.zeros(n_basis)
        coefs[j] = 1.0
        basis_j = BSpline(knots, coefs, degree, extrapolate=False)
        Phi[:, j] = basis_j(tau)

    # Replace NaNs from extrapolate=False (if any endpoints) with 0
    Phi = np.nan_to_num(Phi)

    return Phi,n_basis



def simulate_dynamic_network(R, D, T, M, Lg, Lb,
                             directed=True,time_type='uniform',
                            custom_times=None,
                             density=0.05):

    #R: latent dimension
    #D: degree of basis functiosn for simulating embedding functions
    #T: number of time points
    #M: number of nodes
    #Lg: number of clusters for gamma (out)
    #Lb: number of clusters for beta  (in)
    #directed: whether the network is directed
    #time_type: type of time grid ('uniform' or 'random')
    #custom_times: optional custom time points (overrides time_type if provided)
    #density: target average edge probability
    
        
    # generate time grid
    if time_type == 'uniform':
        times = np.linspace(0, 1, T)
    else:
        times = np.sort(np.concatenate([[0.0], np.random.rand(T-2), [1.0]]))

    if custom_times is not None:
        times = np.asarray(custom_times)
        if times.ndim != 1 or len(times) != T:
            raise ValueError("custom_times must be a 1D array of length T")

    # basis evaluation matrix polynomial basis 
    #Phi = np.vstack([times**d for d in range(D)]).T  # (T, D)

    # basis evaluation matrix B-spline basis
    # For simplicity, fitting the number of basis functions to be 11, hence n_internal_knots=11-D
    Phi,nbasis = build_bspline_basis(times, degree=D, n_internal_knots=11-D)  
    
    # true cluster labels
    labels_gamma = np.random.choice(Lg, size=M)
    labels_beta  = np.random.choice(Lb, size=M)

    # cluster centers
    gamma_centers = np.random.normal(scale=1.0, size=(Lg, R, nbasis))
    beta_centers  = np.random.normal(scale=1.0, size=(Lb, R, nbasis))

    # sample individual parameters
    sigma_gamma = 0.5
    sigma_beta  = 0.5
    gamma = np.array([
        gamma_centers[c] + np.random.normal(scale=sigma_gamma, size=(R, nbasis))
        for c in labels_gamma
    ])
    beta = np.array([
        beta_centers[c] + np.random.normal(scale=sigma_beta, size=(R,nbasis))
        for c in labels_beta
    ])

    # determine intercept shift if density requested
    if density is not None:
        if density <= 0 or density >= 1:
            raise ValueError("density must be in (0,1)")
        b0 = logit(density)
    else:
        b0 = 0.0

    # generate dynamic adjacency
    dyn_adj = np.zeros((T, M, M), dtype=int)
    for ti in range(T):
        Alpha = gamma.dot(Phi[ti])      # (M, R)
        Beta   = beta.dot(Phi[ti])       # (M, R)
        logits = Alpha.dot(Beta.T) + b0  # shift by b0 for density
        probs = expit(logits)
        A = (np.random.rand(M, M) < probs).astype(int)
        if not directed:
            A = ((A + A.T) > 0).astype(int)
        np.fill_diagonal(A, 0) #no self-loops
        dyn_adj[ti] = A
        
    return dyn_adj, times, labels_gamma, labels_beta, gamma_centers, beta_centers, gamma, beta




def simulate_dynamic_network_seasonal(
        R, D, T, M, Lg, Lb,
        directed=True, time_type='uniform',
        custom_times=None,
        density=0.05,
        # --- seasonality controls ---
        season_in_alpha=True,
        season_in_beta=False,
        seasonal_dims_alpha=None,   # list/array of dims in {0,...,R-1} or None
        seasonal_dims_beta=None,    # same for beta
        season_amp_alpha=0.5,       # overall amplitude for alpha seasonality
        season_amp_beta=0.5,        # overall amplitude for beta seasonality
        season_freq_alpha=1.0,      # cycles over [0,1] for alpha (if times in [0,1])
        season_freq_beta=1.0,       # cycles over [0,1] for beta
        random_state=None
    ):
    """
    Simulate a time-dependent (optionally directed) network with cluster-level
    seasonality in the latent embeddings.

    This extends your simulate_dynamic_network by adding cluster-level
    seasonal components shared by nodes in the same cluster.

    Seasonality is added in FUNCTION SPACE, i.e. to Alpha(t) and Beta(t),
    but is clustered: all nodes in cluster c share the same seasonal offset.

    Parameters
    ----------
    R, D, T, M, Lg, Lb, directed, time_type, custom_times, density :
        Same meaning as in simulate_dynamic_network.

    season_in_alpha : bool
        If True, add seasonality to alpha (outgoing) embeddings.

    season_in_beta : bool
        If True, add seasonality to beta (incoming) embeddings.

    seasonal_dims_alpha : list or array or None
        Indices in {0,...,R-1} of embedding dimensions that should have
        seasonality in alpha. If None, all dimensions 0..R-1 are seasonal.

    seasonal_dims_beta : list or array or None
        Same for beta.

    season_amp_alpha : float
        Scale of seasonal component for alpha. Larger -> stronger variation.

    season_amp_beta : float
        Scale of seasonal component for beta.

    season_freq_alpha : float
        Number of cycles of the seasonal pattern over the time span [0,1]
        (assuming times are rescaled to [0,1]).

    season_freq_beta : float
        Same for beta.

    random_state : int or None
        For reproducibility of the random seasonal directions and phases.

    Returns
    -------
    dyn_adj : (T, M, M) int
        Dynamic adjacency matrices.

    times : (T,) float
        Time grid.

    labels_gamma : (M,) int
        Cluster labels for gamma (alpha).

    labels_beta : (M,) int
        Cluster labels for beta.

    gamma_centers : (Lg, R, nbasis)
        Cluster centers in coefficient space for gamma.

    beta_centers : (Lb, R, nbasis)
        Cluster centers in coefficient space for beta.

    gamma : (M, R, nbasis)
        Node-level coefficient matrices for gamma.

    beta : (M, R, nbasis)
        Node-level coefficient matrices for beta.
    """
    rng = np.random.default_rng(random_state)

    # ----- time grid -----
    if time_type == 'uniform':
        times = np.linspace(0, 1, T)
    else:
        times = np.sort(rng.random(T))

    if custom_times is not None:
        times = np.asarray(custom_times)
        if times.ndim != 1 or len(times) != T:
            raise ValueError("custom_times must be a 1D array of length T")

    # ----- basis evaluation (B-splines) -----
    # Phi: (T, nbasis)
    Phi, nbasis = build_bspline_basis(times, degree=D, n_internal_knots=11 - D)

    # ----- true cluster labels -----
    labels_gamma = rng.integers(Lg, size=M)
    labels_beta  = rng.integers(Lb, size=M)

    # ----- cluster centers in coefficient space -----
    gamma_centers = rng.normal(scale=1.0, size=(Lg, R, nbasis))
    beta_centers  = rng.normal(scale=1.0, size=(Lb, R, nbasis))

    # ----- node-level coefficients around centers -----
    sigma_gamma = 0.5
    sigma_beta  = 0.5
    gamma = np.array([
        gamma_centers[c] + rng.normal(scale=sigma_gamma, size=(R, nbasis))
        for c in labels_gamma
    ])
    beta = np.array([
        beta_centers[c] + rng.normal(scale=sigma_beta, size=(R, nbasis))
        for c in labels_beta
    ])

    # ----- density / intercept -----
    if density is not None:
        if density <= 0 or density >= 1:
            raise ValueError("density must be in (0,1)")
        b0 = logit(density)
    else:
        b0 = 0.0

    # ----- seasonality setup -----

    # Which dimensions get seasonality?
    if seasonal_dims_alpha is None:
        seasonal_dims_alpha = np.arange(R)
    else:
        seasonal_dims_alpha = np.asarray(seasonal_dims_alpha, dtype=int)

    if seasonal_dims_beta is None:
        seasonal_dims_beta = np.arange(R)
    else:
        seasonal_dims_beta = np.asarray(seasonal_dims_beta, dtype=int)

    # For each cluster and dimension, draw an amplitude and phase
    # so each cluster has its own seasonal "direction" and phase.
    if season_in_alpha:
        # amplitudes and phases: shape (Lg, R)
        amp_alpha = np.zeros((Lg, R))
        phase_alpha = np.zeros((Lg, R))
        # only for selected dims
        amp_alpha[:, seasonal_dims_alpha] = rng.normal(
            scale=season_amp_alpha, size=(Lg, len(seasonal_dims_alpha))
        )
        phase_alpha[:, seasonal_dims_alpha] = rng.uniform(
            low=0.0, high=2 * np.pi, size=(Lg, len(seasonal_dims_alpha))
        )
    else:
        amp_alpha = phase_alpha = None

    if season_in_beta:
        amp_beta = np.zeros((Lb, R))
        phase_beta = np.zeros((Lb, R))
        amp_beta[:, seasonal_dims_beta] = rng.normal(
            scale=season_amp_beta, size=(Lb, len(seasonal_dims_beta))
        )
        phase_beta[:, seasonal_dims_beta] = rng.uniform(
            low=0.0, high=2 * np.pi, size=(Lb, len(seasonal_dims_beta))
        )
    else:
        amp_beta = phase_beta = None

    # ----- generate dynamic adjacency -----
    dyn_adj = np.zeros((T, M, M), dtype=int)

    for ti in range(T):
        t = times[ti]

        # baseline embeddings from coefficients + B-spline basis
        # Alpha, Beta: (M, R)
        Alpha = gamma.dot(Phi[ti])   # (M, R)
        Beta  = beta.dot(Phi[ti])    # (M, R)

        # add cluster-level seasonality in function space
        if season_in_alpha:
            # seasonal_offsets_gamma[c, r] at time t
            seasonal_offsets_gamma = np.zeros((Lg, R))
            # cos(2π f t + phase)
            seasonal_offsets_gamma[:, :] += amp_alpha * np.cos(
                2 * np.pi * season_freq_alpha * t + phase_alpha
            )
            # apply to each node according to its gamma-cluster
            Alpha += seasonal_offsets_gamma[labels_gamma]

        if season_in_beta:
            seasonal_offsets_beta = np.zeros((Lb, R))
            seasonal_offsets_beta[:, :] += amp_beta * np.cos(
                2 * np.pi * season_freq_beta * t + phase_beta
            )
            Beta += seasonal_offsets_beta[labels_beta]

        # inner products + intercept
        logits = Alpha.dot(Beta.T) + b0
        # stabilize probabilities a bit
        probs = expit(np.clip(logits, -8, 8))

        A = (rng.random((M, M)) < probs).astype(int)
        if not directed:
            A = ((A + A.T) > 0).astype(int)
        np.fill_diagonal(A, 0)  # no self-loops
        dyn_adj[ti] = A

    return dyn_adj, times, labels_gamma, labels_beta, gamma_centers, beta_centers, gamma, beta



def simulate_dynamic_network_block_regime(
        R, D, T, M, Lg, Lb,
        directed=True,
        time_type='uniform',
        custom_times=None,
        density=0.05,
        # --- regime / block controls ---
        n_regimes=2,
        block_pattern='diagonal_to_offdiag',
        random_state=None
    ):
    """
    Simulate a time-dependent (optionally directed) network with:

        logit p_ij(t) = b0 + <Alpha_i(t), Beta_j(t)> / sqrt(R)
                        + Theta^{(r)}[labels_gamma[i], labels_beta[j]],

    where:
        - Alpha_i(t), Beta_j(t) are latent embeddings from B-spline basis.
        - labels_gamma[i]  in {0,...,Lg-1} is the sender community of node i.
        - labels_beta[j]   in {0,...,Lb-1} is the receiver community of node j.
        - Theta^{(r)} is an Lg x Lb community-to-community intensity matrix
          for regime r, and regime r depends on the time index.

    Parameters
    ----------
    R, D, T, M, Lg, Lb, directed, time_type, custom_times, density :
        Same meaning as in simulate_dynamic_network / _seasonal.

    n_regimes : int
        Number of temporal regimes (time is partitioned into n_regimes segments).

    block_pattern : str
        Pattern for Theta^{(r)}:
            'diagonal_to_offdiag' :
                regime 0: strong within-community blocks (approx diagonal),
                regime 1: stronger cross-community blocks.

        Any other string -> each regime gets an independent random Theta.

    random_state : int or None
        For reproducibility.

    Returns
    -------
    dyn_adj : (T, M, M) int
        Dynamic adjacency matrices.

    times : (T,) float
        Time grid.

    labels_gamma : (M,) int
        Sender-community labels (0..Lg-1).

    labels_beta : (M,) int
        Receiver-community labels (0..Lb-1).

    gamma_centers : (Lg, R, nbasis)
        Cluster centers in coefficient space for gamma (sender).

    beta_centers : (Lb, R, nbasis)
        Cluster centers in coefficient space for beta (receiver).

    gamma : (M, R, nbasis)
        Node-level coefficient matrices for gamma.

    beta : (M, R, nbasis)
        Node-level coefficient matrices for beta.

    Theta_list : list of length n_regimes
        Each element is an (Lg, Lb) array Theta^{(r)}.

    b0_list : list of length n_regimes
        Baseline intercept per regime (here typically all equal to logit(density)).

    regime_of_t : (T,) int
        Regime index (0..n_regimes-1) for each time index.
    """
    rng = np.random.default_rng(random_state)

    # ----- time grid -----
    if time_type == 'uniform':
        times = np.linspace(0, 1, T)
    else:
        times = np.sort(rng.random(T))

    if custom_times is not None:
        times = np.asarray(custom_times)
        if times.ndim != 1 or len(times) != T:
            raise ValueError("custom_times must be a 1D array of length T")

    # ----- basis evaluation (B-splines) -----
    # Phi: (T, nbasis)
    Phi, nbasis = build_bspline_basis(times, degree=D, n_internal_knots=11 - D)

    # ----- true cluster labels -----
    labels_gamma = rng.integers(Lg, size=M)
    labels_beta  = rng.integers(Lb, size=M)

    # ----- cluster centers in coefficient space -----
    gamma_centers = rng.normal(scale=1.0, size=(Lg, R, nbasis))
    beta_centers  = rng.normal(scale=1.0, size=(Lb, R, nbasis))

    # ----- node-level coefficients around centers -----
    sigma_gamma = 0.5
    sigma_beta  = 0.5
    gamma = np.array([
        gamma_centers[c] + rng.normal(scale=sigma_gamma, size=(R, nbasis))
        for c in labels_gamma
    ])
    beta = np.array([
        beta_centers[c] + rng.normal(scale=sigma_beta, size=(R, nbasis))
        for c in labels_beta
    ])

    # ----- density / baseline intercept -----
    if density is not None:
        if density <= 0 or density >= 1:
            raise ValueError("density must be in (0,1)")
        base_b0 = logit(density)
    else:
        base_b0 = 0.0

    # ----- regime assignment over time indices -----
    regime_edges = np.linspace(0, T, n_regimes + 1, dtype=int)  # indices 0..T
    regime_of_t = np.zeros(T, dtype=int)
    for r in range(n_regimes):
        start = regime_edges[r]
        end = regime_edges[r + 1]
        regime_of_t[start:end] = r

    # ----- regime-specific Theta^{(r)} and b0^{(r)} -----
    Theta_list = []
    b0_list = []

    for r in range(n_regimes):
        if block_pattern == 'diagonal_to_offdiag':
            Theta = np.zeros((Lg, Lb))

            if r == 0:
                # Regime 0: strong "diagonal" / within-community
                for g in range(Lg):
                    q = g % Lb
                    Theta[g, q] = 3
            else:
                # Regime 1 (and beyond): more cross-community structure
                for g in range(Lg):
                    q_cross = (g + 1) % Lb
                    Theta[g, q_cross] = 3
                # slightly weaken diagonal
                for g in range(Lg):
                    q_diag = g % Lb
                    Theta[g, q_diag] -= -1

            # small noise for irregularity
            Theta += rng.normal(loc=0.0, scale=0.1, size=(Lg, Lb))
        else:
            # Fully random block pattern for each regime
            Theta = rng.normal(scale=1.0, size=(Lg, Lb))

        Theta_list.append(Theta)
        # Here we keep b0 the same across regimes; you can modify if you want
        b0_list.append(base_b0)

    # ----- generate dynamic adjacency -----
    dyn_adj = np.zeros((T, M, M), dtype=int)

    for ti in range(T):
        t = times[ti]
        r = regime_of_t[ti]
        Theta_r = Theta_list[r]
        b0 = b0_list[r]

        # baseline embeddings from coefficients + B-spline basis
        # Alpha, Beta: (M, R)
        Alpha = gamma.dot(Phi[ti])   # (M, R)
        Beta  = beta.dot(Phi[ti])    # (M, R)

        # node-level latent term
        logits_latent = Alpha.dot(Beta.T) / np.sqrt(R)  # (M, M)

        # community-to-community block term
        # Theta_r[labels_gamma[i], labels_beta[j]] for each (i,j)
        block_term = Theta_r[labels_gamma][:, labels_beta]  # (M, M)

        logits = logits_latent + b0 + block_term

        # stabilize
        logits = np.clip(logits, -8, 8)
        probs = expit(logits)

        A = (rng.random((M, M)) < probs).astype(int)
        if not directed:
            A = ((A + A.T) > 0).astype(int)
        np.fill_diagonal(A, 0)  # no self-loops

        dyn_adj[ti] = A

    return (
        dyn_adj,
        times,
        labels_gamma,
        labels_beta,
        gamma_centers,
        beta_centers,
        gamma,
        beta,
        Theta_list,
        b0_list,
        regime_of_t,
    )
