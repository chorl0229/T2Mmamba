import math
from typing import List, Optional, Tuple

import torch

# =============================================================================


# -----------------------------------------------------------------------------
@torch.no_grad()
def detect_keyframes_tsdpc(
    feats: torch.Tensor,  # (B,L,D)
    K: int = 3,
    t: float = 0.02,
    kernel: str = "gaussian",  # 'gaussian' | 'cutoff'
    center_mode: str = "gamma_thresh",
    top_k: int = 3,
    prev_gamma: Optional[torch.Tensor] = None,
) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor]:
    """Detect density-peak keyframes in equal temporal segments. Return sorted indices (including frame zero), saliency weights of shape (B, 1, L), and per-segment gamma scores. Selected frames receive 1 + normalized gamma; other frames receive 1."""
    x = feats.detach().to(dtype=torch.float32)
    B, L, D = x.shape
    if L < 2 * K or L % K:
        raise ValueError(
            "Motion length must be divisible by K and contain at least two frames per segment."
        )
    N, S = L // K, B * K

    segs = x.contiguous().view(S, N, D)  # (S,N,D)
    dist = torch.cdist(segs, segs)  # (S,N,N)

    # ----- dc
    iu = torch.triu_indices(N, N, offset=1, device=x.device)
    k_idx = max(1, int((iu.shape[1]) * t))
    dc = (
        dist[:, iu[0], iu[1]].kthvalue(k_idx, dim=1)[0].clamp_min(1e-8).contiguous().view(S, 1, 1)
    )  # (S,1,1)

    # ----- rho
    if kernel == "cutoff":
        rho = (dist < dc).sum(dim=2, dtype=torch.float32) - 1
    else:
        rho = torch.exp(-((dist / dc) ** 2)).sum(dim=2) - 1  # (S,N)

    # ----- delta
    higher = rho.unsqueeze(1) > rho.unsqueeze(2)
    delta = dist.masked_fill(~higher, float("inf")).amin(dim=2)
    delta = torch.where(torch.isinf(delta), dist.amax(dim=2), delta)

    gamma = rho * delta  # (S,N)
    if prev_gamma is not None:
        assert prev_gamma.shape == gamma.shape
        gamma = prev_gamma

    # ----- pick centres
    if center_mode == "topk":
        mask = torch.zeros_like(gamma, dtype=torch.bool)
        topk_idx = torch.topk(gamma, min(top_k, N), dim=1).indices
        mask.scatter_(1, topk_idx, True)
    else:  # mean+std
        thr = gamma.mean(dim=1, keepdim=True) + gamma.std(dim=1, keepdim=True)
        mask = gamma >= thr

        empty = ~mask.any(dim=1)
        if empty.any():
            fallback = gamma.argmax(dim=1, keepdim=True)
            mask[empty] = False
            mask[empty, fallback[empty, 0]] = True

    # ----- flatten indices
    seg_ids = torch.arange(S, device=x.device)
    vid_ids = (seg_ids // K).unsqueeze(1).expand(-1, N)  # (S,N)
    offsets = (seg_ids % K * N).unsqueeze(1)
    frame_idx = offsets + torch.arange(N, device=x.device)  # (S,N)

    sel = mask.contiguous().view(-1)
    vids_flat = vid_ids.contiguous().view(-1)[sel]
    frames_flat = frame_idx.contiguous().view(-1)[sel]
    gamma_flat = gamma.contiguous().view(-1)[sel]

    # ----- normalize γ per‑video
    min_g = torch.full((B,), float("inf"), device=x.device)
    max_g = torch.full((B,), -float("inf"), device=x.device)
    min_g.scatter_reduce_(0, vids_flat, gamma_flat, reduce="amin")
    max_g.scatter_reduce_(0, vids_flat, gamma_flat, reduce="amax")
    denom = (max_g - min_g).clamp(min=1e-5)
    norm_gamma = (gamma_flat - min_g[vids_flat]) / denom[vids_flat]

    weight = torch.ones((B, 1, L), device=x.device)
    weight[vids_flat, 0, frames_flat] = 1.0 + norm_gamma

    keys_per_video = []
    for b in range(B):
        k = frames_flat[vids_flat == b]
        k = torch.unique(torch.cat([k.new_tensor([0]), k])).sort().values
        keys_per_video.append(k.tolist())

    return keys_per_video, weight, gamma


# =============================================================================


# -----------------------------------------------------------------------------
@torch.no_grad()
def build_phase_matrix_acf(
    feats: torch.Tensor,  # (B,L,D)
    keys_per_video: List[List[int]],
    sig: Optional[torch.Tensor] = None,  # (B,L)
    peak_ratio_th: float = 0.35,
    prom_th: float = 0.10,
    spec_ent_th: float = 0.80,
):
    """Estimate segment periods with FFT autocorrelation. Return sine/cosine features (B, L, 2), phase radians (B, L), segment periods, and periodicity flags. The supplied signal is used when available; otherwise features are averaged."""
    B, L, _ = feats.shape
    device, dtype = feats.device, feats.dtype

    sig = feats.mean(dim=-1) if sig is None else sig.to(device=device, dtype=dtype)
    assert sig.shape == (B, L)

    seg_starts, seg_lens, seg_bids = [], [], []
    for b, keys in enumerate(keys_per_video):
        ends = keys[1:] + [L]
        for s, e in zip(keys, ends):
            seg_starts.append(s)
            seg_lens.append(e - s)
            seg_bids.append(b)

    S = len(seg_starts)
    seg_lens_t = torch.tensor(seg_lens, device=device)
    seg_bids_t = torch.tensor(seg_bids, device=device)
    max_len = max(2, int(seg_lens_t.max().item()))

    # ---------- gather signals ----------
    arange = torch.arange(max_len, device=device)
    idx_pad = torch.tensor(seg_starts, device=device)[:, None] + arange
    mask = arange[None, :] < seg_lens_t[:, None]
    idx_pad = torch.where(mask, idx_pad, torch.zeros_like(idx_pad))

    flat_sig = sig.reshape(-1)
    gather = flat_sig[idx_pad + (seg_bids_t * L)[:, None]] * mask

    # ---------- FFT-ACF ----------
    n_fft = max(4, 1 << (max_len - 1).bit_length())
    spec = torch.fft.rfft(gather, n=n_fft, dim=1)
    acf = torch.fft.irfft(spec * spec.conj(), n=n_fft, dim=1)[..., :max_len]
    R0 = acf[:, 0].clamp_(min=1e-8)
    acf_n = acf / R0[:, None]

    search = acf_n[:, 1:]
    peak_vals, peak_idx = search.max(dim=1)
    prom = peak_vals - search.mean(dim=1)

    power = spec.abs().pow(2)
    p_norm = power / power.sum(dim=1, keepdim=True).clamp_min(1e-12)
    spec_ent = -(p_norm * (p_norm + 1e-12).log()).sum(dim=1) / math.log(p_norm.shape[1])

    is_periodic = (peak_vals > peak_ratio_th) & (prom > prom_th) & (spec_ent < spec_ent_th)

    periods = seg_lens_t.float()
    periods[is_periodic] = peak_idx[is_periodic].float() + 1.0

    # ---------- phase: sinφ, cosφ, φ(rad) ----------
    t_long = torch.arange(max_len, device=device, dtype=dtype)
    t_mat = t_long.unsqueeze(0).expand(S, -1)  # (S,max_len)
    phi = 2 * math.pi * t_mat / periods[:, None]  # (S,max_len)  rad

    sin_mat = phi.sin() * mask
    cos_mat = phi.cos() * mask

    # ---------- scatter back ----------
    phi_mat = torch.zeros((B, L, 2), dtype=dtype, device=device)
    phase_rad_mat = torch.zeros((B, L), dtype=dtype, device=device)  # NEW

    flat_phi = phi_mat.view(-1, 2)
    flat_rad = phase_rad_mat.view(-1)

    dst_idx = (seg_bids_t * L)[:, None] + idx_pad
    valid = mask

    flat_phi[dst_idx[valid], 0] = sin_mat[valid]
    flat_phi[dst_idx[valid], 1] = cos_mat[valid]
    flat_rad[dst_idx[valid]] = phi[valid]  # NEW

    return phi_mat, phase_rad_mat, periods, is_periodic  # NEW
