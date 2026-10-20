"""Periodic Differential Cross-modal Alignment Module (PDCAM)."""

import torch
from torch import nn
import torch.nn.functional as F


class MultiHeadCrossDiffAttn(nn.Module):
    """Cross-Differential Attention with
    ① Phase-Rotary Query   ② Key-frame importance gain ③ token-wise λ
    Args
    ----
    d_model     : hidden dim
    num_heads   : H
    lambda_init : global λ_0"""

    def __init__(self, d_model: int, num_heads: int, lambda_init: float):
        super().__init__()
        assert d_model % num_heads == 0
        self.h = num_heads
        self.dh = d_model // num_heads
        # linear proj
        self.W_q = nn.Linear(d_model, 2 * self.dh * self.h, bias=False)
        self.W_k = nn.Linear(d_model, 2 * self.dh * self.h, bias=False)
        self.W_v = nn.Linear(d_model, 2 * self.dh * self.h, bias=False)
        self.W_o = nn.Linear(2 * self.dh * self.h, d_model, bias=False)

        self.lambda_q1 = nn.Parameter(torch.randn(self.h, self.dh))
        self.lambda_k1 = nn.Parameter(torch.randn(self.h, self.dh))
        self.lambda_q2 = nn.Parameter(torch.randn(self.h, self.dh))
        self.lambda_k2 = nn.Parameter(torch.randn(self.h, self.dh))
        self.lambda_init = lambda_init

        self.alpha_imp = nn.Parameter(torch.tensor(0.5))
        self.beta_phase = nn.Parameter(torch.tensor(1.0))

        # per-head RMSNorm
        self.rms_scale = nn.Parameter(torch.ones(2 * self.dh))
        self.eps = 1e-5
        self._reset_parameters()

    def _reset_parameters(self):
        for m in (self.W_q, self.W_k, self.W_v, self.W_o):
            nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(self.rms_scale, 1.0)

    # --------------------------------------------------------------

    def forward(
        self,
        query_seq: torch.Tensor,  # (B, Lq, D)   motion frames
        context_seq: torch.Tensor,  # (B, Lc, D)   text tokens
        phase_mat_q: torch.Tensor,
        keyframe_imp: torch.Tensor,
        attn_mask: torch.Tensor = None,  # (Lq,Lc) text mask
    ):
        B, Lq, _ = query_seq.shape
        _, Lc, _ = context_seq.shape
        H, dh = self.h, self.dh

        g_q = keyframe_imp.to(query_seq).clamp(min=1.0, max=2.0)
        phase_mat_q = phase_mat_q.to(query_seq)  # (B,Lq)

        beta = self.beta_phase
        cos_q = torch.cos(beta * phase_mat_q).unsqueeze(1).unsqueeze(-1)  # (B,1,Lq,1)
        sin_q = torch.sin(beta * phase_mat_q).unsqueeze(1).unsqueeze(-1)

        Q = self.W_q(query_seq) * g_q.unsqueeze(-1)  # (B,Lq,2Hdh)
        K = self.W_k(context_seq)
        V = self.W_v(context_seq)

        Q = Q.view(B, Lq, H, 2 * dh).transpose(1, 2)  # (B,H,Lq,2dh)
        K = K.view(B, Lc, H, 2 * dh).transpose(1, 2)
        V = V.view(B, Lc, H, 2 * dh).transpose(1, 2)

        Q1, Q2 = Q.chunk(2, dim=-1)  # (B,H,Lq,dh)
        K1, K2 = K.chunk(2, dim=-1)

        Q1_r = Q1 * cos_q - Q2 * sin_q
        Q2_r = Q1 * sin_q + Q2 * cos_q

        K1_r, K2_r = K1, K2

        lam_base = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum(-1))
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum(-1))
            + self.lambda_init
        )  # (H,)
        lam_base = lam_base.view(1, H, 1, 1)

        lam_token = lam_base * (
            1 + self.alpha_imp * (g_q.unsqueeze(1).unsqueeze(-1) - 1.0)
        )  # (B,H,Lq,1)

        phi_q1 = F.softmax(Q1_r, dim=-1)
        phi_q2 = F.softmax(Q2_r, dim=-1)
        phi_k1 = F.softmax(K1_r, dim=2)
        phi_k2 = F.softmax(K2_r, dim=2)

        kv1 = torch.einsum("bhld,bhlv->bhdv", phi_k1, V)  # (B,H,dh,2dh)
        kv2 = torch.einsum("bhld,bhlv->bhdv", phi_k2, V)

        out1 = torch.einsum("bhld,bhdv->bhlv", phi_q1, kv1)  # (B,H,Lq,2dh)
        out2 = torch.einsum("bhld,bhdv->bhlv", phi_q2, kv2)

        O = out1 - lam_token * out2  # (B,H,Lq,2dh)

        O = O.reshape(B * H, Lq, 2 * dh)
        rms = torch.sqrt(O.pow(2).mean(-1, keepdim=True) + self.eps)
        O = (O / rms) * self.rms_scale
        O = O.view(B, H, Lq, 2 * dh).transpose(1, 2)  # (B,Lq,H,2dh)
        O = O.reshape(B, Lq, 2 * dh * H) * (1.0 - self.lambda_init)
        return self.W_o(O)  # (B,Lq,D)
