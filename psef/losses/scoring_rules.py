import torch
import math

PAPER_LOSSES = ("es", "es_unbiased", "l2", "nl2")

__all__ = [
    "PAPER_LOSSES",
    "scoring_loss",
    "energy_score",
    "compute_loss",
    "compute_es",
    "compute_es_unbiased",
    "compute_circle_energy_score",
    "compute_circle_energy_distance",
    "compute_biased_energy_distance",
    "compute_quantile_crps_1d",
    "compute_projected_quantile_crps",
    "compute_projected_quantile_crps_components",
    "compute_variogram_score",
    "compute_vs",
    "compute_ensemble_rank_histogram",
    "summarize_rank_histogram_counts_by_dim",
    "summarize_rank_histogram_counts_by_trajectory",
    "unit_circle_embedding",
    "wasserstein2_multivariate_gaussian",
]


def _validate_loss_name(loss):
    if loss not in PAPER_LOSSES:
        raise ValueError(
            f"Unsupported training loss {loss!r}; choose one of {PAPER_LOSSES}. "
            "Evaluation diagnostics are not training objectives."
        )


def scoring_loss(ensemble, target, loss="es", *, geometry="euclidean", reduction="mean"):
    """Evaluate one of the paper's training objectives on an ensemble batch.

    ``ensemble`` has shape ``[B, N, D]`` and ``target`` has shape ``[B, D]``.
    ``es`` is the energy score of the empirical ensemble, ``es_unbiased``
    uses the appendix's off-diagonal spread normalization, and ``l2`` and
    ``nl2`` compare the ensemble mean with the target. NL2 divides each
    squared error by the target's squared norm plus ``1e-8``.

    For ES on modulo-one scalar angles, use ``geometry="circle"`` to use
    unit-circle chord distances. L2 and NL2 always use the supplied state
    coordinates, matching the training objectives in the paper.
    ``reduction="none"`` returns one value per batch element.
    """
    _validate_loss_name(loss)
    if geometry not in {"euclidean", "circle"}:
        raise ValueError("geometry must be 'euclidean' or 'circle'.")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'.")
    if ensemble.ndim != 3 or target.ndim != 2:
        raise ValueError("Expected ensemble [B,N,D] and target [B,D].")
    if target.shape != (ensemble.shape[0], ensemble.shape[2]):
        raise ValueError("Ensemble and target batch and state dimensions must match.")
    if any(size == 0 for size in ensemble.shape):
        raise ValueError("Ensemble batch, member, and state dimensions must be nonempty.")
    if geometry == "circle" and ensemble.shape[-1] != 1:
        raise ValueError("Circle geometry requires scalar angle states.")

    if loss in {"es", "es_unbiased"}:
        score = compute_es_unbiased if loss == "es_unbiased" else compute_es
        values = score(ensemble.unsqueeze(0), target.unsqueeze(0), geometry=geometry)[0]
    else:
        values = (ensemble.mean(dim=1) - target).square().sum(dim=-1)
        if loss == "nl2":
            values = values / (target.square().sum(dim=-1) + 1e-8)

    if reduction == "none":
        return values
    return values.sum() if reduction == "sum" else values.mean()


def energy_score(ensemble, target, *, unbiased=False, geometry="euclidean", reduction="mean"):
    """Energy score for ``[B,N,D]`` ensembles; see :func:`scoring_loss`."""
    return scoring_loss(
        ensemble, target, "es_unbiased" if unbiased else "es",
        geometry=geometry, reduction=reduction,
    )


def compute_es(ens_states, true_states, norm_p=1, geometry=None):
    """
    Computes the Energy Score (ES).
    ES(F, y) = E_F[||X - y||^norm_p] - (1/2) * E_F[||X - X'||^norm_p]
    where ||.|| is the L2 norm. For classical ES, norm_p is 1.

    Args:
        ens_states (torch.Tensor): Ensemble predictions. Shape: [T, B, N, D].
        true_states (torch.Tensor): Ground truth. Shape: [T, B, D].
        norm_p (int, float): The power to which the L2 norm of distances is raised. Defaults to 1.

    Returns:
        torch.Tensor: Energy Score. Shape: [T, B].
    """
    if geometry == "circle":
        return compute_circle_energy_score(ens_states, true_states, norm_p=norm_p)
    T, B, N, D = ens_states.shape

    if N == 0:
        raise ValueError("Energy Score requires at least one ensemble member.")

    # First term: E_F[||X - y||^norm_p]
    # Approximate E_F by averaging over ensemble members.
    true_expanded = true_states.unsqueeze(2)  # Shape: [T, B, 1, D]
    # L2 norm for distances, then raise to norm_p.
    dist_to_true = torch.norm(ens_states - true_expanded, p=2, dim=-1) # Shape: [T, B, N]
    if norm_p != 1:
        dist_to_true = torch.pow(dist_to_true, norm_p)
    
    term_obs = torch.mean(dist_to_true, dim=2)  # Shape: [T, B]
    
    sum_pairwise_dist = torch.zeros(T, B, device=ens_states.device, dtype=ens_states.dtype)
    for i in range(N):
        for j in range(i + 1, N): # Iterate over distinct pairs (i < j)
            dist_pair = torch.norm(ens_states[:, :, i, :] - ens_states[:, :, j, :], p=2, dim=-1) # Shape: [T, B]
            if norm_p != 1:
                dist_pair = torch.pow(dist_pair, norm_p)
            sum_pairwise_dist += dist_pair
            
    term_pair_expectation = (2 * sum_pairwise_dist) / (N ** 2) # Shape: [T, B]
    
    es = term_obs - 0.5 * term_pair_expectation  # Shape: [T, B]
    return es

def compute_quantile_crps_1d(ens_samples, truth_quantiles, quantile_probs, geometry=None):
    """
    Compute rooted 1D energy distance from quantile-encoded truth.

    This first computes:
        D = E|X - Y| - 0.5 E|X - X'| - 0.5 E|Y - Y'|
    where X, X' are empirical ensemble samples and Y, Y' are from the truth distribution
    represented by quantiles Q(p), then returns ``sqrt(2*D)``. The truth
    expectations are approximated with quadrature weights derived from
    `quantile_probs`.

    With ``geometry='circle'``, the cached values remain angular quantiles,
    but all distances use their 2D unit-circle embeddings. The result is
    chordal ED rather than a scalar CRPS or a sliced ED; no new PF run is needed.

    Equivalences (1D):
    - ``D = integral_R (F(z) - G(z))^2 dz``.
    - The returned value is the rooted energy distance
      ``sqrt(2 * integral_R (F(z) - G(z))^2 dz)``.

    Args:
        ens_samples (torch.Tensor): Shape [..., N], ensemble samples.
        truth_quantiles (torch.Tensor): Shape [..., K], truth quantile values.
        quantile_probs (torch.Tensor): Shape [K], quantile levels in [0, 1].

    Returns:
        torch.Tensor: Shape [...], rooted energy distances (NaN where inputs are invalid).
    """
    if ens_samples.ndim < 1 or truth_quantiles.ndim < 1:
        raise ValueError("ens_samples and truth_quantiles must have at least 1 dimension.")
    if ens_samples.shape[:-1] != truth_quantiles.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch: ens_samples {tuple(ens_samples.shape)} vs "
            f"truth_quantiles {tuple(truth_quantiles.shape)}"
        )
    if quantile_probs.ndim != 1:
        raise ValueError(f"quantile_probs must be 1D, got {tuple(quantile_probs.shape)}")
    if truth_quantiles.shape[-1] != quantile_probs.shape[0]:
        raise ValueError(
            f"Quantile length mismatch: truth_quantiles K={truth_quantiles.shape[-1]} vs "
            f"quantile_probs K={quantile_probs.shape[0]}"
        )

    ens = ens_samples.to(torch.float32)
    q_true = truth_quantiles.to(torch.float32)
    probs = quantile_probs.to(device=ens.device, dtype=torch.float32)

    valid = torch.isfinite(ens).all(dim=-1) & torch.isfinite(q_true).all(dim=-1)
    if not valid.any():
        return torch.full(ens.shape[:-1], float("nan"), device=ens.device, dtype=torch.float32)

    order = torch.argsort(probs)
    probs_sorted = probs.index_select(0, order)
    q_sorted = q_true.index_select(-1, order)

    ens_safe = torch.where(torch.isfinite(ens), ens, torch.zeros_like(ens))
    q_safe = torch.where(torch.isfinite(q_sorted), q_sorted, torch.zeros_like(q_sorted))

    # Quadrature weights over p from trapz-style rule.
    k = int(probs_sorted.numel())
    if k <= 1:
        quad_w = torch.ones_like(probs_sorted)
    else:
        quad_w = torch.zeros_like(probs_sorted)
        quad_w[0] = 0.5 * (probs_sorted[1] - probs_sorted[0])
        quad_w[-1] = 0.5 * (probs_sorted[-1] - probs_sorted[-2])
        if k > 2:
            quad_w[1:-1] = 0.5 * (probs_sorted[2:] - probs_sorted[:-2])
        quad_sum = torch.sum(quad_w)
        if torch.isfinite(quad_sum) and quad_sum > 1e-12:
            quad_w = quad_w / quad_sum
        else:
            quad_w = torch.full_like(probs_sorted, 1.0 / float(max(k, 1)))

    if geometry == "circle":
        energy_distance = compute_circle_energy_distance(
            ens_safe.unsqueeze(-1), q_safe.unsqueeze(-1), weights_y=quad_w
        )
        return energy_distance.masked_fill(~valid, float("nan"))

    # E|X-Y| using weighted truth quantile support.
    term_xy_by_q = torch.abs(ens_safe.unsqueeze(-1) - q_safe.unsqueeze(-2)).mean(dim=-2)  # [..., K]
    w_shape = [1] * (term_xy_by_q.ndim - 1) + [k]
    quad_w_b = quad_w.view(*w_shape)
    term_xy = torch.sum(term_xy_by_q * quad_w_b, dim=-1)  # [...]

    # 0.5 * E|X-X'|
    term_xx = 0.5 * torch.abs(ens_safe.unsqueeze(-1) - ens_safe.unsqueeze(-2)).mean(dim=(-2, -1))  # [...]

    # 0.5 * E|Y-Y'| with quadrature weights.
    q_pair = torch.abs(q_safe.unsqueeze(-1) - q_safe.unsqueeze(-2))  # [..., K, K]
    w_i = quad_w.view(*([1] * (q_pair.ndim - 2)), k, 1)
    w_j = quad_w.view(*([1] * (q_pair.ndim - 2)), 1, k)
    term_yy = 0.5 * torch.sum(q_pair * (w_i * w_j), dim=(-2, -1))  # [...]

    # In 1D, this divergence equals integral (F-G)^2 dz. Restore the
    # conventional rooted energy-distance scale before projection averaging.
    crps_div = term_xy - term_xx - term_yy
    crps_div = torch.clamp(crps_div, min=0.0)
    energy_distance = torch.sqrt(2.0 * crps_div)
    energy_distance = energy_distance.masked_fill(~valid, float("nan"))
    return energy_distance


def compute_projected_quantile_crps_components(
    ens_states,
    state_truth_quantiles,
    quantile_probs,
    pca_truth_quantiles=None,
    pca_directions=None,
    pca_projection_offsets=None,
    max_state_dims=3,
    max_pca_dims=3,
    geometry=None,
):
    """
    Compute projected CRPS divergence components over:
    - first `max_state_dims` state coordinates
    - up to `max_pca_dims` PCA projections (if quantiles + directions are provided)

    Args:
        ens_states (torch.Tensor): [T, B, N, D]
        state_truth_quantiles (torch.Tensor): [T, B, Ds, K]
        quantile_probs (torch.Tensor): [K]
        pca_truth_quantiles (torch.Tensor or None): [T, B, P, K]
        pca_directions (torch.Tensor or None): [T, B, D, P] or [T, B, P, D]
        pca_projection_offsets (torch.Tensor or None): [T, B, D], offsets subtracted
            from ens_states before PCA projection to match centered PCA-score quantiles.

    Returns:
        dict with keys:
            - state_scores: [S, T, B]
            - pca_scores: [P, T, B]
            - state_mean: [T, B]
            - pca_mean: [T, B]
            - overall_mean: [T, B]
    """
    if ens_states.ndim != 4:
        raise ValueError(f"ens_states must be [T,B,N,D], got {tuple(ens_states.shape)}")
    if state_truth_quantiles.ndim != 4:
        raise ValueError(
            f"state_truth_quantiles must be [T,B,Ds,K], got {tuple(state_truth_quantiles.shape)}"
        )
    if ens_states.shape[0] != state_truth_quantiles.shape[0] or ens_states.shape[1] != state_truth_quantiles.shape[1]:
        raise ValueError(
            f"Time/batch mismatch: ens_states {tuple(ens_states.shape[:2])} vs "
            f"state_truth_quantiles {tuple(state_truth_quantiles.shape[:2])}"
        )
    if state_truth_quantiles.shape[-1] != quantile_probs.shape[0]:
        raise ValueError(
            f"Quantile length mismatch: state_truth_quantiles K={state_truth_quantiles.shape[-1]} vs "
            f"quantile_probs K={quantile_probs.shape[0]}"
        )

    T, B, _, D = ens_states.shape
    state_scores = []
    pca_scores = []

    if geometry == "circle":
        if D != 1 or state_truth_quantiles.shape[2] != 1:
            raise ValueError("Circle quantile ED requires scalar angular states and quantiles.")
        score = compute_quantile_crps_1d(
            ens_states[..., 0], state_truth_quantiles[:, :, 0, :],
            quantile_probs, geometry="circle",
        )
        # Raw-angle PCA quantiles do not describe circle-coordinate
        # projections. The legacy SED field stores one full chordal ED.
        return {
            "state_scores": score.unsqueeze(0),
            "pca_scores": torch.empty((0, T, B), device=score.device, dtype=score.dtype),
            "state_mean": score,
            "pca_mean": torch.full_like(score, float("nan")),
            "overall_mean": score,
        }

    n_state_dims = min(int(max_state_dims), D, int(state_truth_quantiles.shape[2]))
    for d_idx in range(n_state_dims):
        score_d = compute_quantile_crps_1d(
            ens_samples=ens_states[:, :, :, d_idx],
            truth_quantiles=state_truth_quantiles[:, :, d_idx, :],
            quantile_probs=quantile_probs,
        )
        state_scores.append(score_d)

    if pca_truth_quantiles is not None and pca_directions is not None:
        if pca_truth_quantiles.ndim != 4:
            raise ValueError(
                f"pca_truth_quantiles must be [T,B,P,K], got {tuple(pca_truth_quantiles.shape)}"
            )
        if pca_truth_quantiles.shape[:2] != (T, B):
            raise ValueError(
                f"pca_truth_quantiles time/batch mismatch: expected {(T, B)}, got {tuple(pca_truth_quantiles.shape[:2])}"
            )
        if pca_truth_quantiles.shape[-1] != quantile_probs.shape[0]:
            raise ValueError(
                f"Quantile length mismatch for PCA: K={pca_truth_quantiles.shape[-1]} vs "
                f"{quantile_probs.shape[0]}"
            )

        dirs = pca_directions
        if dirs.ndim != 4:
            raise ValueError(f"pca_directions must be 4D, got {tuple(dirs.shape)}")
        if dirs.shape[:2] != (T, B):
            raise ValueError(
                f"pca_directions time/batch mismatch: expected {(T, B)}, got {tuple(dirs.shape[:2])}"
            )
        if dirs.shape[2] == D:
            dirs_tb_dp = dirs
        elif dirs.shape[3] == D:
            dirs_tb_dp = dirs.transpose(-1, -2)
        else:
            raise ValueError(
                f"pca_directions must have state dim D={D} in axis 2 or 3, got {tuple(dirs.shape)}"
            )

        dirs_tb_dp = dirs_tb_dp.to(device=ens_states.device, dtype=ens_states.dtype)
        dirs_tb_dp = dirs_tb_dp / torch.clamp(torch.norm(dirs_tb_dp, dim=2, keepdim=True), min=1e-12)

        ens_for_proj = ens_states
        if pca_projection_offsets is not None:
            offsets = torch.as_tensor(
                pca_projection_offsets,
                device=ens_states.device,
                dtype=ens_states.dtype,
            )
            if offsets.shape != (T, B, D):
                raise ValueError(
                    f"pca_projection_offsets must be [T,B,D]={ (T, B, D) }, got {tuple(offsets.shape)}"
                )
            ens_for_proj = ens_states - offsets.unsqueeze(2)

        n_pca_dims = min(int(max_pca_dims), int(pca_truth_quantiles.shape[2]), int(dirs_tb_dp.shape[3]))
        if n_pca_dims > 0:
            proj = torch.einsum("tbnd,tbdp->tbnp", ens_for_proj, dirs_tb_dp[:, :, :, :n_pca_dims])
            for p_idx in range(n_pca_dims):
                score_p = compute_quantile_crps_1d(
                    ens_samples=proj[:, :, :, p_idx],
                    truth_quantiles=pca_truth_quantiles[:, :, p_idx, :],
                    quantile_probs=quantile_probs,
                )
                pca_scores.append(score_p)

    empty_scores = torch.empty((0, T, B), device=ens_states.device, dtype=torch.float32)
    state_scores_stacked = (
        torch.stack(state_scores, dim=0).to(torch.float32) if len(state_scores) > 0 else empty_scores
    )
    pca_scores_stacked = (
        torch.stack(pca_scores, dim=0).to(torch.float32) if len(pca_scores) > 0 else empty_scores
    )

    if state_scores_stacked.shape[0] > 0:
        state_mean = torch.nanmean(state_scores_stacked, dim=0)
    else:
        state_mean = torch.full((T, B), float("nan"), device=ens_states.device, dtype=torch.float32)

    if pca_scores_stacked.shape[0] > 0:
        pca_mean = torch.nanmean(pca_scores_stacked, dim=0)
    else:
        pca_mean = torch.full((T, B), float("nan"), device=ens_states.device, dtype=torch.float32)

    score_parts = []
    if state_scores_stacked.shape[0] > 0:
        score_parts.append(state_scores_stacked)
    if pca_scores_stacked.shape[0] > 0:
        score_parts.append(pca_scores_stacked)

    if len(score_parts) == 0:
        overall_mean = torch.full((T, B), float("nan"), device=ens_states.device, dtype=torch.float32)
    else:
        overall_mean = torch.nanmean(torch.cat(score_parts, dim=0), dim=0)

    return {
        "state_scores": state_scores_stacked,
        "pca_scores": pca_scores_stacked,
        "state_mean": state_mean,
        "pca_mean": pca_mean,
        "overall_mean": overall_mean,
    }


def compute_projected_quantile_crps(
    ens_states,
    state_truth_quantiles,
    quantile_probs,
    pca_truth_quantiles=None,
    pca_directions=None,
    pca_projection_offsets=None,
    max_state_dims=3,
    max_pca_dims=3,
):
    """
    Compute projected CRPS divergence averaged over available state/PCA projections.

    Returns:
        torch.Tensor: [T, B], mean projected divergence over available projections.
    """
    components = compute_projected_quantile_crps_components(
        ens_states=ens_states,
        state_truth_quantiles=state_truth_quantiles,
        quantile_probs=quantile_probs,
        pca_truth_quantiles=pca_truth_quantiles,
        pca_directions=pca_directions,
        pca_projection_offsets=pca_projection_offsets,
        max_state_dims=max_state_dims,
        max_pca_dims=max_pca_dims,
    )
    return components["overall_mean"]


def compute_ensemble_rank_histogram(
    ens_states,
    true_states,
    tie_break="random",
    seed=0,
    return_rank_events=False,
):
    """
    Compute component-wise rank histogram statistics for ensemble calibration checks.

    Procedure:
    1. Treat each state dimension as its own 1D rank-histogram component.
    2. Compute rank r_d = # {x_{n,d} < y_d} in each sample (with tie handling).
    3. Compute RHVar for each state dimension, then average those variances.

    Args:
        ens_states (torch.Tensor): Ensemble predictions [T, B, N, D].
        true_states (torch.Tensor): Truth [T, B, D].
        tie_break (str): "random" or "midpoint" for ties.
        seed (int): RNG seed for random tie-breaking.
        return_rank_events (bool): If True, also return the rank and batch
            trajectory index for every valid sample.  These compact events let
            callers accumulate trajectory histograms without constructing a
            ``[B, D, N+1]`` tensor on every running-metric step.

    Returns:
        dict with keys:
            - counts: Tensor [N+1] (CPU, float32), averaged over state dimensions
            - probabilities: Tensor [N+1] (CPU, float32), averaged over state dimensions
            - counts_by_dim: Tensor [D, N+1] (CPU, int64)
            - probabilities_by_dim: Tensor [D, N+1] (CPU, float32)
            - sample_counts_by_dim: Tensor [D] (CPU, int64)
            - total_samples: int, samples per state dimension (not multiplied by D)
            - num_bins: int
            - num_state_dims: int
            - freq_var: float, mean RHVar across state dimensions
            - freq_var_by_dim: Tensor [D] (CPU, float32)
            - ranks: optional Tensor [K, D] (CPU, int64)
            - trajectory_indices: optional Tensor [K] (CPU, int64)
    """
    if ens_states.ndim != 4 or true_states.ndim != 3:
        raise ValueError(
            f"Expected ens_states [T,B,N,D] and true_states [T,B,D], got "
            f"{tuple(ens_states.shape)} and {tuple(true_states.shape)}"
        )
    if tie_break not in {"random", "midpoint"}:
        raise ValueError(f"tie_break must be 'random' or 'midpoint', got '{tie_break}'")

    T, B, N, D = ens_states.shape
    if true_states.shape != (T, B, D):
        raise ValueError(
            f"Shape mismatch: ens_states is {(T, B, N, D)} but true_states is {tuple(true_states.shape)}"
        )

    # Keep complete finite state samples so every dimension has the same sample count.
    finite_mask = torch.isfinite(true_states).all(dim=-1) & torch.isfinite(ens_states).all(dim=(2, 3))  # [T, B]
    if not finite_mask.any():
        empty_counts_by_dim = torch.zeros((D, N + 1), dtype=torch.int64)
        empty_samples_by_dim = torch.zeros(D, dtype=torch.int64)
        stats = summarize_rank_histogram_counts_by_dim(empty_counts_by_dim, empty_samples_by_dim)
        if return_rank_events:
            stats["ranks"] = torch.empty((0, D), dtype=torch.int64)
            stats["trajectory_indices"] = torch.empty(0, dtype=torch.int64)
        return stats

    ens_valid = ens_states[finite_mask]    # [K, N, D]
    true_valid = true_states[finite_mask]  # [K, D]
    K = ens_valid.shape[0]

    tie_gen = None
    if tie_break == "random":
        tie_gen = torch.Generator(device="cpu")
        tie_gen.manual_seed(int(seed))

    true_col = true_valid.unsqueeze(1)                    # [K, 1, D]
    rank_low = torch.sum(ens_valid < true_col, dim=1)     # [K, D]
    rank_high = torch.sum(ens_valid <= true_col, dim=1)   # [K, D]

    if tie_break == "random":
        span = (rank_high - rank_low).to(torch.float32)   # [K, D], includes 0 when no tie
        rand_cpu = torch.rand((K, D), generator=tie_gen, device="cpu", dtype=torch.float32)
        offset = torch.floor(rand_cpu * (span.cpu() + 1.0)).to(torch.long).to(rank_low.device)
        ranks = rank_low + offset
    else:
        ranks = torch.div(rank_low + rank_high, 2, rounding_mode="floor")

    counts_by_dim = torch.zeros((D, N + 1), device=ens_states.device, dtype=torch.int64)
    for d in range(D):
        counts_by_dim[d] = torch.bincount(ranks[:, d], minlength=N + 1)

    sample_counts_by_dim = torch.full((D,), K, device=ens_states.device, dtype=torch.int64)
    stats = summarize_rank_histogram_counts_by_dim(counts_by_dim, sample_counts_by_dim)
    if return_rank_events:
        stats["ranks"] = ranks.detach().cpu().to(torch.int64)
        stats["trajectory_indices"] = torch.nonzero(
            finite_mask,
            as_tuple=False,
        )[:, 1].detach().cpu().to(torch.int64)
    return stats


def compute_loss(ens_tensor, batch_v, loss_type, ignore_first=0, end_ind=None,
                 valid_B_mask=None, norm_p=1, return_sum=False, *, dataset=None):
    """Paper training objectives for trajectory tensors ``[T,B,N,D]``.

    This adapter retains the training scripts' time-window and validity-mask
    handling. For a single analysis batch, use :func:`scoring_loss` instead.
    Supported objectives are ``es``, ``es_unbiased``, ``l2``, and ``nl2``.
    """
    _validate_loss_name(loss_type)
    energy_geometry = "circle" if str(dataset or "").lower() == "doubling1d" else None
    _, B, _ = batch_v.shape

    full_time_steps = batch_v.size(0)
    if end_ind is None:
        end_ind = full_time_steps - 1
    end_ind = min(end_ind, full_time_steps - 1)

    if ignore_first > end_ind:
        return ens_tensor[:0].sum()

    if valid_B_mask is None:
        valid_B_mask = torch.ones(full_time_steps, B, dtype=torch.bool, device=batch_v.device)
    elif valid_B_mask.ndim == 1:
        valid_B_mask = valid_B_mask.unsqueeze(0).expand(full_time_steps, -1)

    valid = valid_B_mask[ignore_first:end_ind + 1]
    if not valid.any():
        return ens_tensor[:0].sum()
    # Remove invalid trajectories before computing distances so their NaNs
    # cannot enter a valid sample's backward pass.
    ensemble = ens_tensor[ignore_first:end_ind + 1][valid].unsqueeze(0)
    target = batch_v[ignore_first:end_ind + 1][valid].unsqueeze(0)

    if loss_type in {"es", "es_unbiased"}:
        score = compute_es_unbiased if loss_type == "es_unbiased" else compute_es
        values = score(ensemble, target, norm_p=norm_p, geometry=energy_geometry)
    else:
        values = (ensemble.mean(dim=2) - target).square().sum(dim=-1)
        if loss_type == "nl2":
            values = values / (target.square().sum(dim=-1) + 1e-8)

    return values.sum() if return_sum else values.mean()


def _sqrt_newton_schulz(A: torch.Tensor, num_iters: int = 10) -> torch.Tensor:
    """
    Computes the matrix square root of a batch of positive definite matrices.
    Uses the Denman-Beavers iteration (also known as Newton-Schulz iteration)
    for numerical computation.

    Args:
        A (torch.Tensor): The input batch of positive definite matrices of shape (..., d, d).
        num_iters (int): The number of iterations.

    Returns:
        torch.Tensor: The matrix square root of A, with the same shape as A.
    """
    X = A.clone()
    for _ in range(num_iters):
        X_inv = torch.inverse(X)
        X = 0.5 * (X + A @ X_inv)
    return X


def wasserstein2_multivariate_gaussian(
    mean_true: torch.Tensor,
    cov_true: torch.Tensor,
    mean_sample: torch.Tensor,
    cov_sample: torch.Tensor
) -> torch.Tensor:
    """
    Computes the 2-Wasserstein distance between two batches of multivariate Gaussian distributions.

    This function supports two input shapes for batching:
    1. 3D mean tensor: (T, B, d), where T and B are batch dimensions.
    2. 2D mean tensor: (B, d), where B is the batch dimension.

    The output shape will match the batch dimensions of the input.

    Formula: W_2^2(N_1, N_2) = ||μ_1 - μ_2||_2^2 + Tr(Σ_1 + Σ_2 - 2 * (Σ_1^{1/2} Σ_2 Σ_1^{1/2})^{1/2})

    Args:
        mean_true (torch.Tensor): Means of the true distributions, shape (T, B, d) or (B, d).
        cov_true (torch.Tensor): Covariances of the true distributions, shape (T, B, d, d) or (B, d, d).
        mean_sample (torch.Tensor): Means of the sample distributions, shape (T, B, d) or (B, d).
        cov_sample (torch.Tensor): Covariances of the sample distributions, shape (T, B, d, d) or (B, d, d).

    Returns:
        torch.Tensor: The W_2 distance (not squared) with shape (T, B) or (B,).
    """
    # --- Check input shapes and prepare for batch processing ---
    if mean_true.dim() == 3:  # Shape is (T, B, d)
        batch_shape = mean_true.shape[:2]  # (T, B)
        T, B, d = mean_true.shape
        
        # Flatten batch dimensions for processing
        proc_mean_true = mean_true.view(T * B, d)
        proc_cov_true = cov_true.view(T * B, d, d)
        proc_mean_sample = mean_sample.view(T * B, d)
        proc_cov_sample = cov_sample.view(T * B, d, d)

    elif mean_true.dim() == 2:  # Shape is (B, d)
        batch_shape = mean_true.shape[:1] # (B,)
        B, d = mean_true.shape
        
        # Inputs are already in the correct batch format
        proc_mean_true = mean_true
        proc_cov_true = cov_true
        proc_mean_sample = mean_sample
        proc_cov_sample = cov_sample
    else:
        raise ValueError(
            f"Unsupported input shape. Expected a mean tensor of shape (T, B, d) or (B, d), "
            f"but got {mean_true.shape}."
        )
        
    # --- Core W2 distance calculation ---

    # Mean term: ||μ_1 - μ_2||_2^2
    term_mean = torch.sum((proc_mean_true - proc_mean_sample)**2, dim=1)

    # Covariance term
    # Compute Σ_1^{1/2} using a numerically stable iterative method
    sqrt_cov_true = _sqrt_newton_schulz(proc_cov_true)
    
    # Compute the product M = (Σ_1^{1/2} Σ_2 Σ_1^{1/2})
    cov_prod = sqrt_cov_true @ proc_cov_sample @ sqrt_cov_true
    
    # Compute the square root of the product: M^{1/2}
    sqrt_cov_prod = _sqrt_newton_schulz(cov_prod)

    # Compute the trace of the covariance term
    trace_term = torch.diagonal(proc_cov_true + proc_cov_sample - 2 * sqrt_cov_prod, dim1=-2, dim2=-1).sum(-1)
    
    # The trace term should be non-negative, but can be slightly negative due
    # to numerical errors. Clamp it to zero.
    w2_squared = term_mean + torch.relu(trace_term)
    
    # The final W_2 distance is the square root. Clamp to zero for safety.
    w2_dist = torch.sqrt(torch.relu(w2_squared))

    # Reshape the result to match the original batch dimensions
    return w2_dist.view(*batch_shape)

if __name__ == "__main__":
    pass


def unit_circle_embedding(values):
    """Embed scalar states modulo one as (cos(2*pi*x), sin(2*pi*x))."""
    if values.shape[-1] != 1:
        raise ValueError(f"Circle geometry requires scalar angle states, got {values.shape}.")
    angles = 2.0 * math.pi * torch.remainder(values, 1.0)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)

def _circle_mean_distance(x, y, weights_y=None):
    """Exact mean chord distance, with optional probability weights on Y.

    Inputs have shape [..., N] and [..., M]. Sorting Y and accumulating its
    sine/cosine sums evaluates 2*abs(sin(pi*(x-y))) without an N-by-M matrix.
    This is the Euclidean distance of unit-circle embeddings, not arc length.
    Float64 sums avoid cancellation around concentrated posterior clouds.
    """
    x = torch.remainder(x.to(torch.float64), 1.0)
    y = torch.remainder(y.to(torch.float64), 1.0)
    y, order = torch.sort(y, dim=-1)
    if weights_y is None:
        weights = torch.full_like(y, 1.0 / y.shape[-1])
    else:
        weights = weights_y.to(device=y.device, dtype=y.dtype).expand_as(y)
        weights = weights.gather(-1, order)
    cos_y = torch.cos(math.pi * y) * weights
    sin_y = torch.sin(math.pi * y) * weights
    zero = torch.zeros_like(y[..., :1])
    cos_prefix = torch.cat((zero, cos_y.cumsum(dim=-1)), dim=-1)
    sin_prefix = torch.cat((zero, sin_y.cumsum(dim=-1)), dim=-1)
    split = torch.searchsorted(y.contiguous(), x.contiguous(), right=True)
    cos_signed = 2.0 * cos_prefix.gather(-1, split) - cos_prefix[..., -1:]
    sin_signed = 2.0 * sin_prefix.gather(-1, split) - sin_prefix[..., -1:]
    distances = 2.0 * (
        torch.sin(math.pi * x) * cos_signed - torch.cos(math.pi * x) * sin_signed
    )
    return distances.clamp_min(0.0)

def compute_circle_energy_distance(samples_x, samples_y, weights_y=None):
    """Rooted V-statistic ED under unit-circle chord distance.

    Samples have shape [..., N, 1] and [..., M, 1]. Optional Y weights sum
    to one and represent, for example, cached angular quantile quadrature.
    """
    if samples_x.shape[-1] != 1 or samples_y.shape[-1] != 1:
        raise ValueError("Circle energy distance requires scalar angle states.")
    if samples_x.shape[:-2] != samples_y.shape[:-2]:
        raise ValueError("Circle energy distance requires matching leading dimensions.")
    if samples_x.shape[-2] == 0 or samples_y.shape[-2] == 0:
        raise ValueError("Energy distance requires nonempty sample sets.")
    x, y = samples_x[..., 0], samples_y[..., 0]
    xy = _circle_mean_distance(x, y, weights_y).mean(dim=-1)
    xx = _circle_mean_distance(x, x).mean(dim=-1)
    yy_by_y = _circle_mean_distance(y, y, weights_y)
    yy = (yy_by_y.mean(dim=-1) if weights_y is None else
          (yy_by_y * weights_y.to(device=y.device, dtype=torch.float64)).sum(dim=-1))
    result = (2.0 * xy - xx - yy).clamp_min(0.0).sqrt()
    dtype = (torch.float64 if samples_x.dtype == samples_y.dtype == torch.float64
             else torch.float32)
    return result.to(dtype)

def compute_circle_energy_score(ens_states, true_states, unbiased=False, norm_p=1):
    """ES using chord distances, including the U-statistic spread correction."""
    if norm_p != 1:
        score = compute_es_unbiased if unbiased else compute_es
        return score(unit_circle_embedding(ens_states), unit_circle_embedding(true_states), norm_p)
    n = ens_states.shape[-2]
    if n == 0 or (unbiased and n < 2):
        raise ValueError("Unbiased ES needs at least two particles; biased ES needs one.")
    x = ens_states[..., 0].to(torch.float64)
    y = true_states[..., 0].to(torch.float64).unsqueeze(-1)
    obs = (2.0 * torch.sin(math.pi * (x - y)).abs()).mean(dim=-1)
    spread = _circle_mean_distance(x, x).mean(dim=-1)
    if unbiased:
        spread = spread * (n / (n - 1))
    return (obs - 0.5 * spread).to(ens_states.dtype)

def compute_variogram_score(ens_states, true_states, p=1.0, pair_chunk_size=4096):
    """Compute the normalized empirical Variogram Score with uniform weights.

    For every time/batch element, this returns

        mean_{i < j} (|y_i-y_j|^p - mean_n |x_i^n-x_j^n|^p)^2.

    Args:
        ens_states (torch.Tensor): Ensemble states with shape [T, B, N, D].
        true_states (torch.Tensor): Target states with shape [T, B, D].
        p (float): Positive variogram order. Defaults to 1.
        pair_chunk_size (int): Maximum number of dimension pairs materialized
            at once. This limits memory use for high-dimensional states.

    Returns:
        torch.Tensor: Variogram scores with shape [T, B]. For D < 2 the
        empty-pair score is defined as zero.
    """
    if ens_states.ndim != 4 or true_states.ndim != 3:
        raise ValueError(
            "Expected ens_states [T,B,N,D] and true_states [T,B,D], got "
            f"{tuple(ens_states.shape)} and {tuple(true_states.shape)}."
        )
    if ens_states.shape[:2] != true_states.shape[:2] or ens_states.shape[-1] != true_states.shape[-1]:
        raise ValueError(
            "Ensemble and target time, batch, and state dimensions must match, got "
            f"{tuple(ens_states.shape)} and {tuple(true_states.shape)}."
        )
    if ens_states.shape[2] == 0:
        raise ValueError("Variogram Score requires at least one ensemble member.")
    if not math.isfinite(float(p)) or float(p) <= 0:
        raise ValueError(f"Variogram order p must be finite and > 0, got {p}.")
    if int(pair_chunk_size) <= 0:
        raise ValueError(f"pair_chunk_size must be positive, got {pair_chunk_size}.")

    T, B, _, D = ens_states.shape
    if D < 2:
        # A scalar state has no cross-component differences to diagnose.
        return ens_states.sum(dim=(2, 3)) * 0.0

    pair_indices = torch.triu_indices(D, D, offset=1, device=ens_states.device)
    num_pairs = pair_indices.shape[1]
    score_sum = torch.zeros((T, B), device=ens_states.device, dtype=ens_states.dtype)

    for start in range(0, num_pairs, int(pair_chunk_size)):
        pair_chunk = pair_indices[:, start:start + int(pair_chunk_size)]
        i_idx, j_idx = pair_chunk[0], pair_chunk[1]

        target_variogram = torch.abs(true_states[..., i_idx] - true_states[..., j_idx]).pow(p)
        ensemble_variogram = torch.abs(
            ens_states[..., i_idx] - ens_states[..., j_idx]
        ).pow(p).mean(dim=2)
        score_sum = score_sum + torch.sum((target_variogram - ensemble_variogram) ** 2, dim=-1)

    # 1 / C(D, 2) is exactly the requested normalization 2 / (D * (D - 1)).
    return score_sum / num_pairs

def compute_vs(ens_states, true_states, p=1.0, pair_chunk_size=4096):
    """Short alias for :func:`compute_variogram_score`."""
    return compute_variogram_score(
        ens_states=ens_states,
        true_states=true_states,
        p=p,
        pair_chunk_size=pair_chunk_size,
    )

def compute_es_unbiased(ens_states, true_states, norm_p=1, geometry=None):
    """
    Computes the Energy Score (ES) with an unbiased U-statistic estimate of
    the ensemble spread term.

    ES(F, y) = (1/N) * sum_i ||X_i - y||^norm_p
               - (1/(2*N*(N-1))) * sum_{i != j} ||X_i - X_j||^norm_p

    Equivalently, because pairwise distances are symmetric, the second term
    is (1/(N*(N-1))) * sum_{i < j} ||X_i - X_j||^norm_p.

    Args:
        ens_states (torch.Tensor): Ensemble predictions. Shape: [T, B, N, D].
        true_states (torch.Tensor): Ground truth. Shape: [T, B, D].
        norm_p (int, float): The power to which the L2 norm of distances is
            raised. Defaults to 1.

    Returns:
        torch.Tensor: Unbiased Energy Score estimate. Shape: [T, B].
    """
    if geometry == "circle":
        return compute_circle_energy_score(ens_states, true_states, unbiased=True, norm_p=norm_p)
    T, B, N, D = ens_states.shape

    if N < 2:
        raise ValueError("Unbiased Energy Score requires at least two ensemble members.")

    true_expanded = true_states.unsqueeze(2)  # [T, B, 1, D]
    dist_to_true = torch.norm(ens_states - true_expanded, p=2, dim=-1)
    if norm_p != 1:
        dist_to_true = torch.pow(dist_to_true, norm_p)
    term_obs = torch.mean(dist_to_true, dim=2)

    sum_pairwise_dist = torch.zeros(T, B, device=ens_states.device, dtype=ens_states.dtype)
    for i in range(N):
        for j in range(i + 1, N):
            dist_pair = torch.norm(
                ens_states[:, :, i, :] - ens_states[:, :, j, :],
                p=2,
                dim=-1,
            )
            if norm_p != 1:
                dist_pair = torch.pow(dist_pair, norm_p)
            sum_pairwise_dist += dist_pair

    return term_obs - sum_pairwise_dist / (N * (N - 1))

def compute_biased_energy_distance(
    samples_x,
    samples_y,
    pair_chunk_size=256,
):
    """Compute the rooted biased empirical energy distance between sample sets.

    For batched samples ``X`` and ``Y``, first compute

        D = 1/(N*M)   * sum_ij ||X_i - Y_j||_2
            - 1/(2N²) * sum_ij ||X_i - X_j||_2
            - 1/(2M²) * sum_ij ||Y_i - Y_j||_2,

    then return ``sqrt(2*D)``.  Thus the result follows the convention

        ED(X,Y) = sqrt(2 E||X-Y|| - E||X-X'|| - E||Y-Y'||).

    The diagonal zero distances are retained, so both within-sample terms use
    the requested biased V-statistic normalization.  This convention is the
    distribution-vs-distribution analogue of the energy score used in this
    project. Pairwise distances are accumulated in row chunks to bound peak
    memory without changing the normalization.

    Args:
        samples_x (torch.Tensor): Samples with shape ``[B, N, D]``.
        samples_y (torch.Tensor): Samples with shape ``[B, M, D]``.
        pair_chunk_size (int): Maximum number of rows passed to ``cdist`` at
            once.  Must be positive.

    Returns:
        torch.Tensor: One rooted energy-distance value per batch item, shape ``[B]``.
    """
    if samples_x.ndim != 3 or samples_y.ndim != 3:
        raise ValueError(
            "Expected samples_x [B,N,D] and samples_y [B,M,D], got "
            f"{tuple(samples_x.shape)} and {tuple(samples_y.shape)}."
        )
    if samples_x.shape[0] != samples_y.shape[0] or samples_x.shape[2] != samples_y.shape[2]:
        raise ValueError(
            "Sample batch and state dimensions must match, got "
            f"{tuple(samples_x.shape)} and {tuple(samples_y.shape)}."
        )
    if samples_x.shape[1] <= 0 or samples_y.shape[1] <= 0:
        raise ValueError("Energy distance requires at least one sample in each set.")
    if int(pair_chunk_size) <= 0:
        raise ValueError(f"pair_chunk_size must be positive, got {pair_chunk_size}.")
    if samples_x.device != samples_y.device:
        raise ValueError(
            f"Sample tensors must be on the same device, got {samples_x.device} and {samples_y.device}."
        )

    # cdist is not implemented for every low-precision CPU dtype.  Metrics are
    # accumulated in fp32 unless both inputs explicitly request fp64.
    work_dtype = (
        torch.float64
        if samples_x.dtype == torch.float64 and samples_y.dtype == torch.float64
        else torch.float32
    )
    x = samples_x.to(dtype=work_dtype)
    y = samples_y.to(dtype=work_dtype)

    def _pairwise_sum(left, right):
        total = torch.zeros(left.shape[0], device=left.device, dtype=work_dtype)
        # Also cap the approximate cdist output at 16M elements so unusually
        # large test batches do not defeat the row-chunk memory bound.
        memory_limited_rows = max(
            1,
            16_000_000 // max(1, int(left.shape[0]) * int(right.shape[1])),
        )
        chunk_rows = min(int(pair_chunk_size), memory_limited_rows)
        for start in range(0, left.shape[1], chunk_rows):
            distances = torch.cdist(left[:, start:start + chunk_rows], right, p=2)
            total = total + distances.sum(dim=(1, 2))
        return total

    n = int(x.shape[1])
    m = int(y.shape[1])
    cross_term = _pairwise_sum(x, y) / float(n * m)
    x_self_term = _pairwise_sum(x, x) / float(2 * n * n)
    y_self_term = _pairwise_sum(y, y) / float(2 * m * m)
    # This V-statistic is non-negative for Euclidean distance. Clamp tiny
    # negative roundoff before restoring the conventional rooted ED scale.
    energy_divergence = torch.clamp(cross_term - x_self_term - y_self_term, min=0.0)
    return torch.sqrt(2.0 * energy_divergence)

def summarize_rank_histogram_counts_by_dim(counts_by_dim, sample_counts_by_dim=None):
    """
    Summarize component-wise rank histograms without reweighting state dimensions.

    Args:
        counts_by_dim (torch.Tensor): Rank counts with shape [D, N+1].
        sample_counts_by_dim (torch.Tensor or None): Number of valid samples for
            each state dimension. If None, inferred from counts_by_dim.sum(dim=1).

    Returns:
        dict: Averaged histogram and RHVar statistics. ``total_samples`` is the
        number of samples per state dimension, not multiplied by D.
    """
    if counts_by_dim.ndim == 1:
        counts_by_dim = counts_by_dim.unsqueeze(0)
    if counts_by_dim.ndim != 2:
        raise ValueError(f"counts_by_dim must have shape [D, N+1], got {tuple(counts_by_dim.shape)}")

    counts_float = counts_by_dim.to(torch.float64)
    D, num_bins = counts_float.shape
    if sample_counts_by_dim is None:
        sample_counts_by_dim = counts_float.sum(dim=1)
    else:
        sample_counts_by_dim = sample_counts_by_dim.to(device=counts_float.device, dtype=torch.float64).reshape(D)

    valid_dim_mask = sample_counts_by_dim > 0
    probs_by_dim = torch.full_like(counts_float, float("nan"))
    if valid_dim_mask.any():
        probs_by_dim[valid_dim_mask] = (
            counts_float[valid_dim_mask] / sample_counts_by_dim[valid_dim_mask].unsqueeze(1)
        )
        mean_counts = counts_float[valid_dim_mask].mean(dim=0)
        mean_probs = probs_by_dim[valid_dim_mask].mean(dim=0)
        freq_var_by_dim = torch.var(probs_by_dim[valid_dim_mask], dim=1, unbiased=False)
        freq_var = torch.mean(freq_var_by_dim)

        valid_sample_counts = sample_counts_by_dim[valid_dim_mask]
        if torch.all(valid_sample_counts == valid_sample_counts[0]):
            total_samples = int(valid_sample_counts[0].item())
        else:
            total_samples = int(torch.round(torch.mean(valid_sample_counts)).item())
    else:
        mean_counts = torch.zeros(num_bins, device=counts_float.device, dtype=torch.float64)
        mean_probs = torch.full((num_bins,), float("nan"), device=counts_float.device, dtype=torch.float64)
        freq_var_by_dim = torch.full((D,), float("nan"), device=counts_float.device, dtype=torch.float64)
        freq_var = torch.tensor(float("nan"), device=counts_float.device, dtype=torch.float64)
        total_samples = 0

    return {
        "counts": mean_counts.detach().cpu().to(torch.float32),
        "probabilities": mean_probs.detach().cpu().to(torch.float32),
        "counts_by_dim": counts_by_dim.detach().cpu(),
        "probabilities_by_dim": probs_by_dim.detach().cpu().to(torch.float32),
        "sample_counts_by_dim": sample_counts_by_dim.detach().cpu().to(torch.int64),
        "total_samples": total_samples,
        "num_bins": int(num_bins),
        "num_state_dims": int(D),
        "freq_var": float(freq_var.item()),
        "freq_var_by_dim": freq_var_by_dim.detach().cpu().to(torch.float32),
    }

def summarize_rank_histogram_counts_by_trajectory(
    counts_by_traj_dim,
    sample_counts_by_traj_dim=None,
):
    """Summarize rank histograms independently for every batch trajectory.

    The per-trajectory RHVar is computed by first taking the population
    variance of the normalized rank frequencies for each state dimension and
    then averaging those variances across valid state dimensions.  This is the
    trajectory-level analogue of :func:`summarize_rank_histogram_counts_by_dim`.

    Args:
        counts_by_traj_dim (torch.Tensor): Rank counts with shape
            ``[B, D, N+1]``.
        sample_counts_by_traj_dim (torch.Tensor or None): Valid sample counts
            with shape ``[B, D]``.  If omitted, they are inferred by summing
            the histogram bins.

    Returns:
        dict: CPU tensors containing ``freq_var_by_traj`` (raw RHVar),
        ``total_samples_by_traj`` (samples per state dimension),
        ``freq_var_times_samples_by_traj``, and ``valid_traj_mask``.
    """
    if counts_by_traj_dim.ndim != 3:
        raise ValueError(
            "counts_by_traj_dim must have shape [B, D, N+1], got "
            f"{tuple(counts_by_traj_dim.shape)}"
        )

    counts_float = counts_by_traj_dim.to(torch.float64)
    B, D, _ = counts_float.shape
    if sample_counts_by_traj_dim is None:
        sample_counts = counts_float.sum(dim=-1)
    else:
        if sample_counts_by_traj_dim.numel() != B * D:
            raise ValueError(
                "sample_counts_by_traj_dim must have shape [B, D], got "
                f"{tuple(sample_counts_by_traj_dim.shape)} for B={B}, D={D}"
            )
        sample_counts = sample_counts_by_traj_dim.to(
            device=counts_float.device,
            dtype=torch.float64,
        ).reshape(B, D)

    valid_dim_mask = sample_counts > 0
    probabilities = torch.full_like(counts_float, float("nan"))
    if valid_dim_mask.any():
        probabilities[valid_dim_mask] = (
            counts_float[valid_dim_mask] / sample_counts[valid_dim_mask].unsqueeze(-1)
        )

    freq_var_by_traj_dim = torch.var(probabilities, dim=-1, unbiased=False)
    valid_dim_count_by_traj = valid_dim_mask.sum(dim=1)
    valid_traj_mask = valid_dim_count_by_traj > 0

    freq_var_by_traj = torch.full((B,), float("nan"), device=counts_float.device, dtype=torch.float64)
    total_samples_by_traj = torch.zeros((B,), device=counts_float.device, dtype=torch.int64)
    if valid_traj_mask.any():
        valid_variances = torch.where(
            valid_dim_mask,
            freq_var_by_traj_dim,
            torch.zeros_like(freq_var_by_traj_dim),
        )
        freq_var_by_traj[valid_traj_mask] = (
            valid_variances[valid_traj_mask].sum(dim=1)
            / valid_dim_count_by_traj[valid_traj_mask].to(torch.float64)
        )

        valid_sample_sum = torch.where(
            valid_dim_mask,
            sample_counts,
            torch.zeros_like(sample_counts),
        ).sum(dim=1)
        mean_sample_count = (
            valid_sample_sum[valid_traj_mask]
            / valid_dim_count_by_traj[valid_traj_mask].to(torch.float64)
        )
        total_samples_by_traj[valid_traj_mask] = torch.round(mean_sample_count).to(torch.int64)

    freq_var_times_samples = (
        freq_var_by_traj * total_samples_by_traj.to(dtype=torch.float64)
    )
    return {
        "freq_var_by_traj": freq_var_by_traj.detach().cpu().to(torch.float32),
        "total_samples_by_traj": total_samples_by_traj.detach().cpu(),
        "freq_var_times_samples_by_traj": freq_var_times_samples.detach().cpu().to(torch.float32),
        "valid_traj_mask": valid_traj_mask.detach().cpu(),
        "valid_traj_count": int(valid_traj_mask.sum().item()),
    }
