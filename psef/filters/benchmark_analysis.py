import torch
import math
import time # For timing analysis steps
from tqdm import tqdm
from psef.filters.localization import pairwise_distances, dist2coeff
# import matplotlib.pyplot as plt # Uncomment for plotting GC test or RMSEs

# ##############################################################################
# # Utility Functions
# ##############################################################################

def center_ensemble(E, rescale=False):
    """
    Centers the ensemble E along the second dimension (dim=1).

    Args:
        E (torch.Tensor): Ensemble tensor (batch_size x N_particles x d_state).
        rescale (bool): If True, rescale anomalies for unbiased covariance estimate.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Centered anomalies, ensemble mean.
    """
    # Calculate mean along dim=1
    x = torch.mean(E, dim=1, keepdims=True)
    X_centered = E - x

    if rescale:
        # Get the size of the dimension along which mean was computed
        N = E.shape[1]
        if N > 1:
            # Rescale for unbiased covariance
            X_centered *= torch.sqrt(torch.tensor(N / (N - 1), device=E.device, dtype=E.dtype))

    return X_centered, x

def apply_inflation(ensemble, inflation_factor):
    """
    Applies multiplicative inflation to ensemble anomalies.

    Args:
        ensemble (torch.Tensor): Ensemble tensor (batch_size x N_particles x d_state).
        inflation_factor (float): Multiplicative inflation factor.

    Returns:
        torch.Tensor: Inflated ensemble (batch_size x N_particles x d_state).
    """
    if inflation_factor is None or inflation_factor == 1.0:
        return ensemble

    # center_ensemble now expects a 3D tensor and operates on dim=1
    anomalies, mean_ens = center_ensemble(ensemble, rescale=False)
    # anomalies: (B, N_particles, d_state), mean_ens: (B, 1, d_state)
    # inflation_factor is scalar, broadcasts with anomalies
    # mean_ens broadcasts correctly with (inflation_factor * anomalies)
    inflated_ensemble = mean_ens + inflation_factor * anomalies
    return inflated_ensemble

def matrix_sqrt_psd(A, tol=1e-9):
    """
    Compute the square root of symmetric positive semi-definite matrices.
    A = V S V^T. Returns V S^(1/2) V^T. Handles batched inputs.

    Args:
        A (torch.Tensor): Symmetric PSD matrix or batch of matrices (..., N, N).
        tol (float): Tolerance for eigenvalue clamping to ensure non-negativity.

    Returns:
        torch.Tensor: Matrix square root (..., N, N).
    """
    # torch.linalg.eigh handles batched inputs (e.g., batch_size x N x N)
    eigenvalues, eigenvectors = torch.linalg.eigh(A)
    # Clamp eigenvalues to be non-negative before sqrt
    eigenvalues_sqrt = torch.sqrt(torch.clamp(eigenvalues, min=tol))

    # Reconstruct the matrix square root
    # eigenvectors @ diag_matrix @ eigenvectors_transposed
    # This handles both batched (A.ndim > 2) and single (A.ndim = 2) cases correctly
    # due to how torch.diag_embed and batched matrix multiply (@) work.
    # .transpose(-2, -1) is robust for batched or non-batched.
    return eigenvectors @ torch.diag_embed(eigenvalues_sqrt) @ eigenvectors.transpose(-2, -1)

def robust_eigh(A, cond_threshold=1e6):
    """
    A truly robust wrapper for torch.linalg.eigh.
    It first checks for non-finite values in the input `A` before computing
    the condition number to prevent linalg errors.

    Input:
    - A (torch.Tensor): Batch of square matrices, shape (B, N, N).
    - cond_threshold (float): Max valid condition number.

    Output:
    - (torch.Tensor, torch.Tensor): Eigenvalues (B, N) and Eigenvectors (B, N, N).
    """
    B, N, _ = A.shape
    device = A.device
    dtype = torch.float32 if not A.is_floating_point() else A.dtype

    finite_mask = torch.all(torch.isfinite(A), dim=(-2, -1))
    cond_nums = torch.full((B,), float('inf'), device=device, dtype=dtype)

    if finite_mask.any():
        A_finite = A[finite_mask]
        cond_nums[finite_mask] = torch.linalg.cond(A_finite)

    valid_mask = cond_nums <= cond_threshold

    eigvals = torch.full((B, N), float('nan'), device=device, dtype=dtype)
    eigvecs = torch.full((B, N, N), float('nan'), device=device, dtype=dtype)

    if valid_mask.any():
        L_valid, V_valid = torch.linalg.eigh(A[valid_mask])
        eigvals[valid_mask] = L_valid
        eigvecs[valid_mask] = V_valid
    
    return eigvals, eigvecs

# ##############################################################################
# # Bootstrap Particle Filter (Analysis Step Only)
# ##############################################################################

from torch import vmap

# Version 2 removes the per-particle epsilon that biased resampling and diagnostics.
PF_WEIGHT_VERSION = 2

def bootstrap_particle_filter_analysis(
    particles_forecast,      # (batch_size, N_particles, d_state)
    observation_y,           # (batch_size, d_obs) or (d_obs,)
    observation_operator,    # callable or torch.Tensor of shape (d_obs, d_state)
    sigma_y,                 # float (std dev of observation noise)
    resampling_method="multinomial",
    resample_on_cpu=False,   # bool: If True, moves weight/index calculations to CPU
    sigma_reg=None,          # compatibility: paper BPF has no resampling jitter
    use_half_precision=False,# bool: If True, use float16 to save memory
    max_chunk_size=5000,     # int: Max particles to process at once for non-matrix operators
    return_diagnostics=False,# bool: If True, also return PF weight/resampling diagnostics
):
    """
    Performs batch analysis (update & resampling) for the paper Bootstrap Particle Filter.
    Likelihoods and weights use at least float32, including when particles use
    float16. Diagnostics describe normalized weights before resampling.

    Args:
        particles_forecast (torch.Tensor): Forecasted particles of shape (batch_size, N_particles, d_state).
        observation_y (torch.Tensor): Observation tensor of shape (batch_size, d_obs) or (d_obs,).
        observation_operator (callable or torch.Tensor): The observation mapping.
                                 - If callable: a function y_pred = h(x_forecast).
                                 - If torch.Tensor: A matrix H of shape (d_obs, d_state).
        sigma_y (float): Standard deviation of the observation noise.
        resampling_method (str): Resampling method, either "multinomial" or "systematic".
        resample_on_cpu (bool): If True, computes weights and indices on CPU to conserve GPU memory.
        sigma_reg (None or 0): Compatibility argument; the paper uses no resampling jitter.
        use_half_precision (bool): If True, converts key tensors to float16.
        max_chunk_size (int): Max particles for vectorized call (only for callable operators).

    Returns:
        - If return_diagnostics=False:
            torch.Tensor: The analysis particles of shape (batch_size, N_particles, d_state).
        - If return_diagnostics=True:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]
            diagnostics keys:
                - ess: effective sample size [B]
                - weight_entropy: Shannon entropy of weights [B]
                - weight_abundance: exp(entropy), effective abundance/perplexity [B]
    """
    if sigma_reg not in (None, 0.0):
        raise ValueError("The paper BPF uses no resampling jitter; sigma_reg must be None or 0.")
    batch_size, N_particles, d_state = particles_forecast.shape
    device = particles_forecast.device
    original_dtype = particles_forecast.dtype

    if N_particles == 0:
        return particles_forecast

    # 1. Precision Handling
    compute_dtype = torch.float16 if use_half_precision else original_dtype
    weight_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32
    particles_forecast = particles_forecast.to(compute_dtype)
    if observation_y is not None:
        observation_y = observation_y.to(compute_dtype)

    # 2. Update (Compute Weights)
    if observation_y is not None:
        if observation_y.ndim == 1:
            obs_y_broadcastable = observation_y.view(1, 1, -1)
        elif observation_y.ndim == 2:
            obs_y_broadcastable = observation_y.unsqueeze(1)
        else:
            raise ValueError("observation_y must be a 1D or 2D tensor.")

        if isinstance(observation_operator, torch.Tensor):
            H = observation_operator.to(device=device, dtype=compute_dtype)
            if H.shape[1] != d_state:
                raise ValueError(f"Matrix shape mismatch: H requires {d_state} columns, but has {H.shape[1]}")
            y_forecast = particles_forecast @ H.T
            diff_sq = ((obs_y_broadcastable.to(weight_dtype) - y_forecast.to(weight_dtype)) / sigma_y) ** 2
            log_weights = -0.5 * torch.sum(diff_sq, dim=2)
        elif callable(observation_operator):
            log_weights = torch.zeros(batch_size, N_particles, device=device, dtype=weight_dtype)
            vectorized_op = vmap(vmap(observation_operator))
            for i in range(0, N_particles, max_chunk_size):
                chunk_end = min(i + max_chunk_size, N_particles)
                particles_chunk = particles_forecast[:, i:chunk_end, :]
                y_forecast_chunk = vectorized_op(particles_chunk)
                diff_sq_chunk = ((obs_y_broadcastable.to(weight_dtype) - y_forecast_chunk.to(weight_dtype)) / sigma_y) ** 2
                log_weights[:, i:chunk_end] = -0.5 * torch.sum(diff_sq_chunk, dim=2)
        else:
            raise TypeError("observation_operator must be a callable or a torch.Tensor")
            
        weights = torch.softmax(log_weights, dim=1)

    else:
        weights = torch.full((batch_size, N_particles), 1.0 / N_particles, device=device, dtype=weight_dtype)

    if not torch.isfinite(weights).all():
        raise ValueError("PF likelihoods cannot be normalized: check particles, observations, and sigma_y.")

    # 3. Resampling. Do not add epsilon: N * eps is significant for large N.
    # Out-of-place normalization also prevents mutations through .to() aliases.
    resample_device = torch.device("cpu") if resample_on_cpu else device
    resample_dtype = weight_dtype
    
    weights_resample = weights.to(device=resample_device, dtype=resample_dtype)
    
    weights_resample = weights_resample / weights_resample.sum(dim=1, keepdim=True)

    if resampling_method == "multinomial":
        indices = torch.multinomial(weights_resample, N_particles, replacement=True)
    elif resampling_method == "systematic":
        cdf = torch.cumsum(weights_resample, dim=1)
        cdf = cdf / cdf[:, -1:]
        cdf[:, -1] = 1.0
        u_start = torch.rand(batch_size, 1, device=resample_device, dtype=resample_dtype) / N_particles
        u_uniform_strata = torch.arange(N_particles, device=resample_device, dtype=resample_dtype) / N_particles
        u_samples = u_start + u_uniform_strata.unsqueeze(0)
        indices = torch.searchsorted(cdf, u_samples, right=True).clamp_(0, N_particles - 1)
    else:
        raise ValueError(f"Unknown resampling method: {resampling_method}")

    indices = indices.to(device=device)
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    particles_analysis = particles_forecast[batch_indices, indices]

    diagnostics = None
    if return_diagnostics:
        # Double-precision reductions keep million-particle diagnostics accurate.
        weights_diag = weights.to(dtype=torch.float64)
        weights_diag = weights_diag / weights_diag.sum(dim=1, keepdim=True)
        ess = torch.sum(weights_diag.square(), dim=1).reciprocal().clamp(1.0, float(N_particles))
        entropy = -torch.sum(weights_diag * torch.log(weights_diag.clamp_min(torch.finfo(torch.float64).tiny)), dim=1)
        entropy = entropy.clamp(0.0, math.log(N_particles))
        abundance = torch.exp(entropy).clamp(1.0, float(N_particles))
        diagnostics = {
            "ess": ess.to(torch.float32),
            "weight_entropy": entropy.to(torch.float32),
            "weight_abundance": abundance.to(torch.float32),
        }

    # Final type casting
    if use_half_precision:
        particles_analysis = particles_analysis.to(original_dtype)

    if return_diagnostics:
        return particles_analysis, diagnostics
    return particles_analysis


# ##############################################################################
# # Ensemble Kalman Filters (EnKF) (Analysis Step Only)
# ##############################################################################

def _enkf_pert_obs_analysis(
    ensemble_f,             # (B, N_ensemble, d_state)
    observation_y,          # (B, d_obs) or (d_obs,)
    observation_operator_ens, # (B, N_ensemble, d_state) -> (B, N_ensemble, d_obs)
    sigma_y,                # scalar or (B,)
    localization_matrix_Lxy=None, # (d_state, d_obs), broadcasts
    localization_matrix_Lyy=None  # (d_obs, d_obs), broadcasts
):
    """ EnKF with Perturbed Observations - Analysis Step (Batched) """
    batch_size, N_ensemble, d_state = ensemble_f.shape
    
    if observation_y.ndim == 1:
        obs_y_eff = observation_y.unsqueeze(0) 
        d_obs = observation_y.shape[0]
    else:
        obs_y_eff = observation_y 
        d_obs = observation_y.shape[-1]
        if obs_y_eff.shape[0] != batch_size and obs_y_eff.shape[0] != 1:
             raise ValueError("Batch size of observation_y must match ensemble_f or be 1.")

    device = ensemble_f.device
    dtype = ensemble_f.dtype

    ensemble_y_f = observation_operator_ens(ensemble_f)

    Af, _ = center_ensemble(ensemble_f, rescale=False)
    AYf, _ = center_ensemble(ensemble_y_f, rescale=False)

    scaling_factor = 1.0 / (N_ensemble - 1) if N_ensemble > 1 else 1.0
    
    Pxy = (Af.transpose(-2, -1) @ AYf) * scaling_factor
    Pyy = (AYf.transpose(-2, -1) @ AYf) * scaling_factor

    if localization_matrix_Lxy is not None:
        Pxy = Pxy * localization_matrix_Lxy
    if localization_matrix_Lyy is not None:
        Pyy = Pyy * localization_matrix_Lyy

    if isinstance(sigma_y, torch.Tensor) and sigma_y.ndim == 1 and sigma_y.shape[0] == batch_size:
        R_val = sigma_y.view(batch_size, 1, 1)**2
        R_obs = torch.eye(d_obs, device=device, dtype=dtype).unsqueeze(0) * R_val
    else:
        R_obs = (sigma_y**2) * torch.eye(d_obs, device=device, dtype=dtype)

    innovation_cov = Pyy + R_obs

    # --- MODIFICATION START ---
    # Add a small regularization term to innovation_cov to improve stability
    epsilon = 1e-6 # Regularization strength; adjust if necessary
    
    # Ensure reg_identity is correctly broadcastable for batched innovation_cov
    if innovation_cov.ndim == 3 and batch_size > 0 : # Batched
        reg_identity = torch.eye(d_obs, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
    elif innovation_cov.ndim == 2: # Non-batched (should not occur if inputs are batched)
         reg_identity = torch.eye(d_obs, device=device, dtype=dtype)
    else: # Handles batch_size = 0 or other unexpected dims for innovation_cov
        reg_identity = torch.eye(d_obs, device=device, dtype=dtype).unsqueeze(0)


    innovation_cov_reg = innovation_cov + epsilon * reg_identity
    # --- MODIFICATION END ---
    
    try:
        # K^T = solve(S_reg, Pxy^T) -> K = (solve(S_reg, Pxy^T))^T
        kalman_gain_T = torch.linalg.solve(innovation_cov_reg, Pxy.transpose(-2, -1))
        kalman_gain = kalman_gain_T.transpose(-2, -1)
    except torch.linalg.LinAlgError: # Catches errors like singularity if solve fails
        # Fallback to pseudo-inverse if solve fails even with regularization
        kalman_gain = Pxy @ torch.linalg.pinv(innovation_cov_reg)

    if isinstance(sigma_y, torch.Tensor) and sigma_y.ndim == 1 and sigma_y.shape[0] == batch_size:
        sigma_y_expanded = sigma_y.view(batch_size, 1, 1)
    else:
        sigma_y_expanded = sigma_y

    obs_perturbations = sigma_y_expanded * torch.randn(batch_size, N_ensemble, d_obs, device=device, dtype=dtype)
    perturbed_obs = obs_y_eff.unsqueeze(1) + obs_perturbations
    innovations = perturbed_obs - ensemble_y_f
    ensemble_a = ensemble_f + innovations @ kalman_gain.transpose(-2, -1)

    return ensemble_a, kalman_gain


def _esrf_analysis( # Ensemble Randomized Square Root Filter (ETKF variant) - Batched
    ensemble_f,             # (B, N_ensemble, d_state)
    observation_y,          # (B, d_obs) or (d_obs,)
    observation_operator_ens, # (B, N_ensemble, d_state) -> (B, N_ensemble, d_obs)
    sigma_y                 # scalar or (B,)
):
    """ Ensemble Randomized Square Root Filter (ETKF) - Analysis Step (Batched) """
    batch_size, N_ensemble, d_state = ensemble_f.shape
    device = ensemble_f.device
    dtype = ensemble_f.dtype

    if observation_y.ndim == 1:
        obs_y_eff = observation_y.unsqueeze(0) # (1, d_obs)
    else:
        obs_y_eff = observation_y # (B, d_obs)
        if obs_y_eff.shape[0] != batch_size and obs_y_eff.shape[0] != 1:
             raise ValueError("Batch size of observation_y must match ensemble_f or be 1.")
    
    # N1: (N_ensemble - 1)
    N1_val = max(N_ensemble - 1.0, 1.0) # scalar

    # ensemble_y_f: (B, N_ensemble, d_obs)
    ensemble_y_f = observation_operator_ens(ensemble_f)

    # Af: (B, N_ensemble, d_state), mean_f: (B, 1, d_state)
    Af, mean_f = center_ensemble(ensemble_f, rescale=False)
    # AYf: (B, N_ensemble, d_obs), mean_yf: (B, 1, d_obs)
    AYf, mean_yf = center_ensemble(ensemble_y_f, rescale=False)

    # Prepare sigma_y for division, ensure it's (B,1,1) or scalar
    if isinstance(sigma_y, torch.Tensor) and sigma_y.ndim > 0:
        sigma_y_sq_inv = (1.0 / sigma_y**2).view(-1, 1, 1) # (B,1,1) or (1,1,1)
    else: # scalar
        sigma_y_sq_inv = 1.0 / (sigma_y**2)

    if AYf.shape[-1] == 1:
        # For one observation C = (N-1) I + u u^T / sigma_y^2.
        # Apply its inverse and symmetric inverse square root through this
        # rank-one update, avoiding B x N x N matrices and an eigendecomposition.
        # This is the same ETKF mean and symmetric ensemble transform below.
        scaled_norm_sq = AYf.square().sum(dim=1, keepdim=True) * sigma_y_sq_inv
        eigenvalue = N1_val + scaled_norm_sq
        sqrt_eigenvalue = eigenvalue.sqrt()
        cross_anomalies = AYf.transpose(-2, -1) @ Af
        mean_a = mean_f + (
            (obs_y_eff.unsqueeze(1) - mean_yf) * sigma_y_sq_inv / eigenvalue
        ) * cross_anomalies
        # Rationalizing (1 - sqrt(N1 / eigenvalue)) / ||u||^2 also
        # handles constant observation ensembles without dividing by zero.
        transform_coefficient = sigma_y_sq_inv / (
            sqrt_eigenvalue * (sqrt_eigenvalue + math.sqrt(N1_val))
        )
        ensemble_a = mean_a + Af - (AYf * transform_coefficient) @ cross_anomalies
        # Preserve robust_eigh's finite-input and condition-number cutoff.
        condition_number = eigenvalue / N1_val
        valid = torch.isfinite(condition_number) & (condition_number <= 1e6)
        ensemble_a = torch.where(valid, ensemble_a, torch.full_like(ensemble_a, float('nan')))
        return ensemble_a, None

    # C_tilde_sym: (B, N_ensemble, N_ensemble)
    # Original AYf @ AYf.T is (N_ens, N_y) @ (N_y, N_ens) -> (N_ens, N_ens)
    # Batched: (B, N_ens, N_y) @ (B, N_y, N_ens) -> (B, N_ens, N_ens)
    C_tilde_sym = (AYf @ AYf.transpose(-2, -1)) * sigma_y_sq_inv + \
                  N1_val * torch.eye(N_ensemble, device=device, dtype=dtype).unsqueeze(0)
    eig_vals, eig_vecs = robust_eigh(C_tilde_sym) # eig_vals (B,N), eig_vecs (B,N,N)
    eig_vals_clamped = torch.clamp(eig_vals, min=1e-9)

    # T_transform_matrix: (B, N_ensemble, N_ensemble)
    T_transform_matrix = eig_vecs @ torch.diag_embed(eig_vals_clamped**-0.5) @ \
                         eig_vecs.transpose(-2, -1) * torch.sqrt(torch.tensor(N1_val, device=device, dtype=dtype))
    # Pw_term: (B, N_ensemble, N_ensemble)
    Pw_term = eig_vecs @ torch.diag_embed(eig_vals_clamped**-1) @ eig_vecs.transpose(-2, -1)

    # innovation_dy: (B, 1, d_obs)
    innovation_dy = (obs_y_eff.unsqueeze(1) - mean_yf)
    # w_gain_transpose: (B, 1, N_ensemble)
    w_gain_transpose = (innovation_dy @ AYf.transpose(-2, -1)) @ Pw_term * sigma_y_sq_inv

    # mean_a: (B, 1, d_state)
    mean_a = mean_f + w_gain_transpose @ Af
    # Af_updated: (B, N_ensemble, d_state)
    Af_updated = T_transform_matrix @ Af # T operates on rows of Af
    # ensemble_a: (B, N_ensemble, d_state)
    ensemble_a = mean_a + Af_updated

    return ensemble_a, None


def _letkf_core_etkf_update(
    local_E_f_mean,     # (B, N_x_local)
    local_A_f,          # (B, N_ens, N_x_local)
    eff_AY_f_anom,      # (B, N_ens, N_y_local)
    eff_d_f_innov,      # (B, N_y_local)
    N_ensemble
):
    """ Core ETKF update for local patches (Batched), assuming R_eff = I. """
    device = local_A_f.device; dtype = local_A_f.dtype
    batch_size = local_A_f.shape[0]
    N1_val = max(N_ensemble - 1.0, 1.0) # scalar

    # Pa_tilde_inv_sqrt: (B, N_ensemble, N_ensemble)
    Pa_tilde_inv_sqrt = eff_AY_f_anom @ eff_AY_f_anom.transpose(-2, -1) + \
                        N1_val * torch.eye(N_ensemble, device=device, dtype=dtype).unsqueeze(0)

    eig_vals, eig_vecs = robust_eigh(Pa_tilde_inv_sqrt)
    eig_vals_clamped = torch.clamp(eig_vals, min=1e-9)

    # T_transform: (B, N_ensemble, N_ensemble)
    T_transform = eig_vecs @ torch.diag_embed(eig_vals_clamped**-0.5) @ \
                  eig_vecs.transpose(-2, -1) * torch.sqrt(torch.tensor(N1_val, device=device, dtype=dtype))
    # Pw: (B, N_ensemble, N_ensemble)
    Pw = eig_vecs @ torch.diag_embed(eig_vals_clamped**-1) @ eig_vecs.transpose(-2, -1)

    # w_gain_transpose: (B, 1, N_ensemble)
    w_gain_transpose = (eff_d_f_innov.unsqueeze(1) @ eff_AY_f_anom.transpose(-2, -1)) @ Pw

    # local_mean_a: (B, N_x_local)
    # (w_gain_transpose @ local_A_f) is (B, 1, N_x_local)
    mean_update_term = (w_gain_transpose @ local_A_f).squeeze(1) # (B, N_x_local)
    local_mean_a = local_E_f_mean + mean_update_term

    # local_A_a: (B, N_ensemble, N_x_local)
    local_A_a = T_transform @ local_A_f

    return local_mean_a, local_A_a


def _letkf_analysis(
    ensemble_f,             # (B, N_ensemble, d_state)
    observation_y,          # (B, d_obs) or (d_obs,)
    observation_operator_ens, # (B, N_ensemble, d_state) -> (B, N_ensemble, d_obs)
    sigma_y,                # scalar observation error standard deviation
    localization_radius,    # scalar
    coords_state,           # (d_state, D_coord_state)
    coords_obs,             # (d_obs, D_coord_obs)
    domain=None     # (D_coord_state,) or (D_coord_obs,)
):
    """ Local Ensemble Transform Kalman Filter (LETKF) - Analysis Step (Batched) """
    batch_size, N_ensemble, d_state = ensemble_f.shape
    device = ensemble_f.device; dtype = ensemble_f.dtype

    if observation_y.ndim == 1:
        obs_y_eff = observation_y.unsqueeze(0) # (1, d_obs)
        d_obs = observation_y.shape[0]
    else:
        obs_y_eff = observation_y # (B, d_obs)
        d_obs = observation_y.shape[-1]
        if obs_y_eff.shape[0] != batch_size and obs_y_eff.shape[0] != 1:
             raise ValueError("Batch size of observation_y must match ensemble_f or be 1.")

    # ensemble_y_f: (B, N_ensemble, d_obs)
    ensemble_y_f = observation_operator_ens(ensemble_f)
    # Af_global: (B, N_ensemble, d_state), mean_f_global: (B, 1, d_state)
    Af_global, mean_f_global = center_ensemble(ensemble_f, rescale=False)
    # AYf_global: (B, N_ensemble, d_obs), mean_yf_global: (B, 1, d_obs)
    AYf_global, mean_yf_global = center_ensemble(ensemble_y_f, rescale=False)

    # innovation_mean_global: (B, 1, d_obs)
    innovation_mean_global = obs_y_eff.unsqueeze(1) - mean_yf_global
    
    # Transform observations and innovations by R^-1/2 (here R = sigma_y^2 * I)
    AYf_global_transformed = AYf_global / sigma_y         # (B, N_ensemble, d_obs)
    innovation_mean_global_transformed = innovation_mean_global / sigma_y # (B, 1, d_obs)

    # Initialize analysis ensemble parts
    ensemble_a_mean_parts = torch.zeros_like(mean_f_global) # (B, 1, d_state)
    ensemble_a_anom_parts = torch.zeros_like(Af_global)   # (B, N_ensemble, d_state)

    # Loop over each state variable to update it locally
    for k_state_idx in range(d_state):
        # current_mean_f_k: (B, 1) mean of k-th state var for all batches
        current_mean_f_k = mean_f_global[:, :, k_state_idx]
        # current_Af_k: (B, N_ensemble, 1) anomalies of k-th state var
        current_Af_k = Af_global[:, :, k_state_idx].unsqueeze(-1)

        # --- Localization: This part is NOT batched over `batch_size` ---
        # --- It's computed once per k_state_idx as coords are shared ---
        # Coords for k-th state var: (1, D_coord)
        coord_k_state = coords_state[k_state_idx].unsqueeze(0)

        # Distances from k-th state variable to all observations: (1, d_obs)
        # Assumes pairwise_distances can handle (N,D) (M,D) -> (N,M) inputs
        # or a specific 2D version is used for these non-batched coordinates.
        dist_state_k_to_obs = pairwise_distances(
            coord_k_state, coords_obs, domain=domain
        ).squeeze(0) # -> (d_obs,)
        
        rho_k = dist2coeff(dist_state_k_to_obs, localization_radius) # (d_obs,)
        local_obs_indices = torch.where(rho_k > 1e-6)[0] # (N_y_local_k,)
        
        if len(local_obs_indices) == 0: # No observations influence this state variable
            ensemble_a_mean_parts[:, :, k_state_idx] = current_mean_f_k
            ensemble_a_anom_parts[:, :, k_state_idx] = current_Af_k.squeeze(-1)
            continue

        # Select local observations for this k_state_idx
        # These are now batched over `batch_size`
        # AYf_local_k_transformed: (B, N_ensemble, N_y_local_k)
        AYf_local_k = AYf_global_transformed[:, :, local_obs_indices]
        # innov_local_k_transformed: (B, 1, N_y_local_k)
        innov_local_k = innovation_mean_global_transformed[:, :, local_obs_indices]
        
        # Apply localization weights to observations (sqrt_rho acts on transformed obs anoms)
        rho_local_k_weights = rho_k[local_obs_indices] # (N_y_local_k,)
        # sqrt_rho_local_k broadcastable: (1, 1, N_y_local_k)
        sqrt_rho_local_k_bcast = torch.sqrt(rho_local_k_weights).view(1, 1, -1)

        # eff_AYf_k_anom: (B, N_ensemble, N_y_local_k)
        eff_AYf_k_anom = AYf_local_k * sqrt_rho_local_k_bcast
        # eff_innov_k: (B, 1, N_y_local_k) -> squeezed to (B, N_y_local_k)
        eff_innov_k = (innov_local_k * sqrt_rho_local_k_bcast).squeeze(1)

        # Core ETKF update for (k_state_idx, and all batches)
        # current_mean_f_k is (B,1), current_Af_k is (B, N_ens, 1)
        updated_mean_k, updated_A_k = _letkf_core_etkf_update(
            current_mean_f_k, current_Af_k,
            eff_AYf_k_anom, eff_innov_k, N_ensemble
        )
        # updated_mean_k: (B,1), updated_A_k: (B, N_ensemble, 1)

        ensemble_a_mean_parts[:, :, k_state_idx] = updated_mean_k
        ensemble_a_anom_parts[:, :, k_state_idx] = updated_A_k.squeeze(-1)

    ensemble_a = ensemble_a_mean_parts + ensemble_a_anom_parts
    return ensemble_a, None

## Iterative ensemble Kalman filter
def _ienks_analysis(
    ensemble_f,
    observation_y,
    observation_operator_ens,
    sigma_y,
    sigma_v,
    # --- Localization and Model Args ---
    localization_radius,
    coords_state=None,
    coords_obs=None,
    domain=None,
    model_propagator=None,
    model_rhs=None,
    model_dt=None,
    solve_with_pinv=False,
    # --- iEnKS hyperparameters ---
    upd_a='Sqrt',
    Lag=1,
    nIter=10,
    wtol=1e-5,
    steps_between_analyses=5
):
    if upd_a not in {"PertObs", "Sqrt"}:
        raise ValueError("IEnKF update must be PertObs or Sqrt.")
    B, N, D_state = ensemble_f.shape
    device = ensemble_f.device
    dtype = ensemble_f.dtype

    if observation_y.ndim == 1:
        y = observation_y.unsqueeze(0)
    else:
        y = observation_y
    
    if isinstance(sigma_y, torch.Tensor) and sigma_y.ndim > 0:
        R_inv_sqrt = (1.0 / sigma_y).view(1, 1, -1)
    else:
        R_inv_sqrt = 1.0 / sigma_y

    N1 = N - 1
    X0_global, x0_global = center_ensemble(ensemble_f)
    eye_N = torch.eye(N, device=device, dtype=dtype).unsqueeze(0)
    _warned_discrete_solve = [False]
    _warned_discrete_eigh = [False]
    _warned_continuous_solve = [False]
    _warned_continuous_eigh = [False]

    def _ridge_solve_batch(A_in, B_in):
        """
        Solve A X = B with a robust ridge normal-equation fallback:
            (A^T A + lambda I) X = A^T B
        Returns:
            out, any_failed
        """
        A_safe = torch.nan_to_num(A_in, nan=0.0, posinf=1e12, neginf=-1e12)
        B_safe = torch.nan_to_num(B_in, nan=0.0, posinf=1e12, neginf=-1e12)
        out = torch.empty_like(B_safe)
        eye_single = torch.eye(N, device=device, dtype=dtype)
        ridge_list = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
        any_failed = False

        for b in range(A_safe.shape[0]):
            Ab = A_safe[b]
            Bb = B_safe[b]
            rhs = Ab.transpose(-2, -1) @ Bb
            gram = Ab.transpose(-2, -1) @ Ab
            gram = 0.5 * (gram + gram.transpose(-2, -1))

            solved = False
            for lam in ridge_list:
                try:
                    evals, U = torch.linalg.eigh(gram + lam * eye_single)
                    evals = torch.clamp(evals, min=1e-12)
                    tmp = U.transpose(-2, -1) @ rhs
                    out[b] = U @ (tmp / evals.unsqueeze(-1))
                    solved = True
                    break
                except RuntimeError:
                    continue

            if not solved:
                out[b] = Bb
                any_failed = True

        return out, any_failed

    def _solve_left(A, Bmat):
        if solve_with_pinv:
            out, any_failed = _ridge_solve_batch(A, Bmat)
            if any_failed and not _warned_discrete_solve[0]:
                print("[WARN] iEnKS discrete solve fallback activated (ridge-eigh failed).")
                _warned_discrete_solve[0] = True
            return out
        try:
            return torch.linalg.solve(A.contiguous(), Bmat.contiguous())
        except RuntimeError as err:
            # Keep original path for healthy batches; only fallback on linear-algebra failure.
            if not _warned_continuous_solve[0]:
                print(f"[WARN] iEnKS solve failed ({err}). Falling back to ridge solve for this step.")
                _warned_continuous_solve[0] = True
            out, _ = _ridge_solve_batch(A, Bmat)
            return out

    def _eigh_cov(C):
        def _stable_eigh_batch(C_in, warn_flag, warn_msg):
            C_sym = 0.5 * (C_in + C_in.transpose(-2, -1))
            C_sym = torch.nan_to_num(C_sym, nan=0.0, posinf=1e12, neginf=-1e12)
            eye_single = torch.eye(N, device=device, dtype=dtype)
            eigvals_list = []
            eigvecs_list = []

            for b in range(C_sym.shape[0]):
                Cb = C_sym[b]
                solved = False
                for eps in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
                    try:
                        Lb, Ub = torch.linalg.eigh(Cb + eps * eye_single)
                        eigvals_list.append(Lb)
                        eigvecs_list.append(Ub)
                        solved = True
                        break
                    except RuntimeError:
                        continue

                if not solved:
                    eigvals_list.append(torch.ones(N, device=device, dtype=dtype))
                    eigvecs_list.append(eye_single)
                    if not warn_flag[0]:
                        print(warn_msg)
                        warn_flag[0] = True

            return torch.stack(eigvals_list, dim=0), torch.stack(eigvecs_list, dim=0)

        # Discrete-map path avoids robust_eigh(cond/solve stack) on CPU MKL.
        if solve_with_pinv:
            return _stable_eigh_batch(
                C,
                _warned_discrete_eigh,
                "[WARN] iEnKS discrete eigh fallback activated (identity eigensystem used).",
            )

        eig_vals, eig_vecs = robust_eigh(C)
        finite_mask = torch.isfinite(eig_vals).all(dim=-1) & torch.isfinite(eig_vecs).all(dim=(-2, -1))
        if finite_mask.all():
            return eig_vals, eig_vecs

        eig_vals_fb, eig_vecs_fb = _stable_eigh_batch(
            C,
            _warned_continuous_eigh,
            "[WARN] iEnKS continuous eigh fallback activated (robust_eigh produced non-finite values).",
        )
        eig_vals = torch.where(finite_mask.unsqueeze(-1), eig_vals, eig_vals_fb)
        eig_vecs = torch.where(finite_mask.unsqueeze(-1).unsqueeze(-1), eig_vecs, eig_vecs_fb)
        return eig_vals, eig_vecs

    def propagate_ensemble_in_window(ens_in):
        ens_flat = ens_in.view(B * N, D_state)
        num_model_steps = Lag * steps_between_analyses
        propagated_ens = ens_flat
        for _ in range(num_model_steps):
            propagated_ens = model_propagator(model_rhs, propagated_ens, 0, model_dt)
        sigma_v_eff = 0.0 if sigma_v is None else sigma_v
        propagated_ens += torch.randn_like(propagated_ens, device=propagated_ens.device) * sigma_v_eff
        return propagated_ens.view(B, N, D_state)
    
    # ============================================================================
    # --- Conditional Path: Global or Local Analysis ---
    # ============================================================================

    if localization_radius is None:
        w = torch.zeros(B, N, 1, device=device, dtype=dtype)
        # NOTE: Use a real batched tensor (repeat) instead of expand(stride=0),
        # which can trigger MKL/LAPACK issues for batched solves on some CPU setups.
        T = eye_N.repeat(B, 1, 1)
        D_pert = None

        for iteration in range(nIter):
            E_iter = x0_global + T @ X0_global + (X0_global.transpose(-1, -2) @ w).transpose(-1, -2)
            E_fwd = propagate_ensemble_in_window(E_iter)
            Eo = observation_operator_ens(E_fwd)

            Y, xo_obs = center_ensemble(Eo)
            dy_eff = (y.unsqueeze(1) - xo_obs) * R_inv_sqrt
            Y_eff = Y * R_inv_sqrt
            
            za = float(N1)
            # Tinv = torch.linalg.inv(T)
            # Y_iter = Tinv @ Y_eff
            Y_iter = _solve_left(T, Y_eff)
            
            C_tilde = (Y_iter @ Y_iter.transpose(-2, -1)) + za * eye_N

            eig_vals, U = _eigh_cov(C_tilde)
            eig_vals_clamped = torch.clamp(eig_vals, min=1e-9)
            Cow1 = U @ torch.diag_embed(1.0 / eig_vals_clamped) @ U.transpose(-2, -1)
            
            grad = (Y_iter @ dy_eff.transpose(-2, -1)) - za * w
            dw = Cow1 @ grad

            if "Sqrt" in upd_a:
                T = U @ torch.diag_embed(1.0 / torch.sqrt(eig_vals_clamped)) @ U.transpose(-2,-1) * math.sqrt(N1)
            elif "PertObs" in upd_a:
                if iteration == 0:
                    _D_pert = torch.randn_like(Y_eff)
                    D_pert = _D_pert - _D_pert.mean(dim=1, keepdim=True)
                gradT = -(Y_eff + D_pert) @ Y_iter.transpose(-2, -1) + N1 * (eye_N - T)
                T = T + gradT @ Cow1
            
            w_new = w + dw
            if ((w_new - w).norm(p=2, dim=1)**2 / N).mean() < wtol: w = w_new; break
            w = w_new
        
        final_delta_mean = (X0_global.transpose(-2, -1) @ w).transpose(-1, -2)
        final_X_smoothed = T @ X0_global

    else:
        if coords_state is None or coords_obs is None:
            raise ValueError("coords_state and coords_obs must be provided for localization.")
            
        final_delta_mean = torch.zeros_like(x0_global)
        final_X_smoothed = torch.zeros_like(X0_global)

        for k_state_idx in range(D_state):
            coord_k_state = coords_state[k_state_idx].unsqueeze(0)
            dist_k_to_obs = pairwise_distances(coord_k_state, coords_obs, domain=domain).squeeze(0)
            rho_k = dist2coeff(dist_k_to_obs, localization_radius)
            local_obs_indices = torch.where(rho_k > 1e-6)[0]

            X0_k = X0_global[:, :, k_state_idx].unsqueeze(-1)

            if len(local_obs_indices) == 0:
                final_delta_mean[:, :, k_state_idx] = 0.0
                final_X_smoothed[:, :, k_state_idx] = X0_k.squeeze(-1)
                continue
            
            y_local = y[:, local_obs_indices]
            rho_local_k = rho_k[local_obs_indices]
            sqrt_rho_bcast = torch.sqrt(rho_local_k).view(1, 1, -1)
            
            w_k = torch.zeros(B, N, 1, device=device, dtype=dtype)
            # Keep the same robust batched layout choice as the global path.
            T_k = eye_N.repeat(B, 1, 1)
            D_pert_local = None

            for iteration in range(nIter):
                E_iter = x0_global + T_k @ X0_global + (X0_global.transpose(-2, -1) @ w_k).transpose(-1, -2)
                E_fwd = propagate_ensemble_in_window(E_iter)
                Eo = observation_operator_ens(E_fwd)

                Eo_local = Eo[:, :, local_obs_indices]
                Y_local, xo_obs_local = center_ensemble(Eo_local)
                dy_local_eff = (y_local.unsqueeze(1) - xo_obs_local) * R_inv_sqrt * sqrt_rho_bcast
                Y_local_eff = Y_local * R_inv_sqrt * sqrt_rho_bcast
                
                za = float(N1)
                # Tinv_k = torch.linalg.inv(T_k)
                # Y_iter_local = Tinv_k @ Y_local_eff
                Y_iter_local = _solve_left(T_k, Y_local_eff)

                C_tilde = (Y_iter_local @ Y_iter_local.transpose(-2, -1)) + za * eye_N
                eig_vals, U = _eigh_cov(C_tilde)
                eig_vals_clamped = torch.clamp(eig_vals, min=1e-9)
                Cow1 = U @ torch.diag_embed(1.0 / eig_vals_clamped) @ U.transpose(-2, -1)

                grad = (Y_iter_local @ dy_local_eff.transpose(-2, -1)) - za * w_k
                dw_k = Cow1 @ grad
                
                if "Sqrt" in upd_a:
                    T_k = U @ torch.diag_embed(1.0 / torch.sqrt(eig_vals_clamped)) @ U.transpose(-2,-1) * math.sqrt(N1)
                elif "PertObs" in upd_a:
                    if iteration == 0:
                        _D_pert_local = torch.randn_like(Y_local_eff)
                        D_pert_local = _D_pert_local - _D_pert_local.mean(dim=1, keepdim=True)
                    gradT_k = -(Y_local_eff + D_pert_local) @ Y_iter_local.transpose(-2, -1) + N1 * (eye_N - T_k)
                    T_k = T_k + gradT_k @ Cow1
                
                w_k_new = w_k + dw_k
                if ((w_k_new - w_k).norm(p=2, dim=1)**2 / N).mean() < wtol: w_k = w_k_new; break
                w_k = w_k_new
            
            delta_mean_k = (X0_k.transpose(-2, -1) @ w_k).transpose(-1, -2)
            X_smoothed_k = T_k @ X0_k
            final_delta_mean[:, :, k_state_idx] = delta_mean_k.squeeze(-1)
            final_X_smoothed[:, :, k_state_idx] = X_smoothed_k.squeeze(-1)

    E_smoothed_at_start = x0_global + final_delta_mean + final_X_smoothed
    return E_smoothed_at_start, None


# EnKF analysis
def ensemble_kalman_filter_analysis(
    ensemble_f,                 # (B, N_ensemble, d_state)
    observation_y,              # (B, d_obs) or (d_obs,) or None
    observation_operator_ens,   # (B, N_ensemble, d_state) -> (B, N_ensemble, d_obs)
    sigma_y,                    # scalar or (B,)
    sigma_v,                    # scalar or (B,)
    method="EnKF-PertObs",
    inflation_factor=1.0,       # scalar
    # --- Parameters for Covariance Localization (e.g., for EnKF-PertObs) ---
    localization_matrix_Lxy=None, # (d_state, d_obs)
    localization_matrix_Lyy=None, # (d_obs, d_obs)
    # --- SHARED Parameters for Observation Space Localization (LETKF, iEnKS) ---
    localization_radius=None,   # scalar or None
    coords_state=None,          # (d_state, D_coord)
    coords_obs=None,            # (d_obs, D_coord)
    localization_domain=None,   # (D_coord,)
    # --- Parameters for iEnKS ---
    ienks_lag=1,
    ienks_niter=5,
    ienks_wtol=1e-5,
    model_args=None             # Dict for model propagator info needed by iEnKS
):
    """
    Main dispatcher for ensemble Kalman filter analysis (Batched).
    Now supports localized iEnKS.
    """
    kalman_gain_or_transform = None
    ensemble_a_raw = None

    if observation_y is None: # No observation, forecast is analysis
        ensemble_a_raw = ensemble_f
    elif method == "EnKF-PertObs":
        ensemble_a_raw, kalman_gain_or_transform = _enkf_pert_obs_analysis(
            ensemble_f, observation_y, observation_operator_ens, sigma_y,
            localization_matrix_Lxy, localization_matrix_Lyy
        )
    elif method == "ESRF": # ETKF variant
        ensemble_a_raw, kalman_gain_or_transform = _esrf_analysis(
            ensemble_f, observation_y, observation_operator_ens, sigma_y
        )
    elif method == "LETKF":
        if localization_radius is None or \
            coords_state is None or \
            coords_obs is None:
            raise ValueError("LETKF requires localization_radius, coords_state, and coords_obs.")
        ensemble_a_raw, kalman_gain_or_transform = _letkf_analysis(
            ensemble_f, observation_y, observation_operator_ens, sigma_y,
            localization_radius, coords_state,
            coords_obs, localization_domain
        )
    elif method in {"iEnKS-PertObs", "iEnKS-Sqrt"}:
        if model_args is None:
            raise ValueError("iEnKS methods require 'model_args' dictionary.")
        
        # Extract update type from method name, e.g., "iEnKS-Sqrt" -> "Sqrt"
        try:
            update_type = method.split('-', 1)[1]
        except IndexError:
            raise ValueError(f"Invalid iEnKS method format: {method}. Expected 'iEnKS-UpdateType'.")

        ensemble_a_raw, kalman_gain_or_transform = _ienks_analysis(
            # Standard DA args
            ensemble_f, observation_y, observation_operator_ens, sigma_y, sigma_v,
            # Localization args
            localization_radius=localization_radius,
            coords_state=coords_state,
            coords_obs=coords_obs,
            domain=localization_domain,
            # Model args
            model_propagator=model_args['propagator'],
            model_rhs=model_args['rhs'],
            model_dt=model_args['dt'],
            steps_between_analyses=model_args['steps_between_analyses'],
            solve_with_pinv=model_args.get('solve_with_pinv', False),
            # iEnKS hyperparams
            upd_a=update_type,
            Lag=ienks_lag,
            nIter=ienks_niter,
            wtol=ienks_wtol,
        )
    else:
        raise ValueError(f"Unknown EnKF method: {method}")

    # Apply inflation to the raw analysis ensemble
    ensemble_analysis = apply_inflation(ensemble_a_raw, inflation_factor)

    return ensemble_analysis, kalman_gain_or_transform
