# Portions derived from Vision Mamba and timm.
# Copyright (c) 2015-present, Facebook, Inc. All rights reserved.
# See THIRD_PARTY_NOTICES.md for retained upstream license terms.
"""Periodicity-saliency Mamba blocks and PDCAM integration."""

import math
from functools import partial
from typing import Optional
import torch
from torch import nn, Tensor
from timm.models.layers import DropPath, trunc_normal_, lecun_normal_
from timm.models.vision_transformer import _load_weights
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
from .Key import detect_keyframes_tsdpc, build_phase_matrix_acf
from .DiffCrossattention import MultiHeadCrossDiffAttn


class ResidualCrossAttentionLayer(nn.Module):
    def __init__(
        self,
        dim1,
        dim2,
        num_heads: int = 8,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        residual_in_fp32: bool = False,
        layer_idx: int = 1,
    ):
        super(ResidualCrossAttentionLayer, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.num_heads = num_heads
        lambda_init = 0.8

        # Multi-Head Attention Layer
        self.residual_in_fp32 = residual_in_fp32
        self.cross_attention = MultiHeadCrossDiffAttn(
            d_model=dim1,
            num_heads=num_heads,
            lambda_init=lambda_init,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        hidden_states,
        residual,
        condition_tensor,
        cond_indices,
        phase_rad_mat,
        Key_weight,
    ):
        """
        input_tensor :B, D, L
        condition_tensor: B, L, D
        """
        B, _, _ = hidden_states.shape

        if residual is None:
            processed_residual = hidden_states
        else:
            processed_residual = residual + self.drop_path(hidden_states)

        if self.residual_in_fp32:
            processed_residual = processed_residual.to(torch.float32)

        if cond_indices.numel() == 0:
            return hidden_states, processed_residual

        selected_states = hidden_states[cond_indices]  # (batch_size, seq_length, feat_dim)
        phase_mat_q = torch.cat(
            [torch.zeros(B, 1).to(selected_states.device), phase_rad_mat], dim=1
        )
        keyframe_imp = Key_weight.squeeze(1)
        phase_mat_q = phase_mat_q[cond_indices]
        keyframe_imp = keyframe_imp[cond_indices]

        attended_states = self.cross_attention(
            selected_states, condition_tensor[cond_indices], phase_mat_q, keyframe_imp
        )

        hidden_states[cond_indices] = attended_states

        return hidden_states, processed_residual


class Block(nn.Module):
    def __init__(
        self,
        dim,
        mixer_cls,
        norm_cls=nn.LayerNorm,
        fused_add_norm=False,
        residual_in_fp32=False,
        drop_path=0.0,
        layer_idx=None,
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Transformer block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        # import ipdb; ipdb.set_trace()
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(self.norm, (nn.LayerNorm, RMSNorm)), (
                "Only LayerNorm and RMSNorm are supported for fused_add_norm"
            )

        self.cross_attn = ResidualCrossAttentionLayer(
            dim1=dim,
            dim2=dim,
            num_heads=8,
            dropout=0.1,
            drop_path=0.1,
            residual_in_fp32=residual_in_fp32,
            layer_idx=layer_idx + 1,
        )

    def forward(
        self,
        hidden_states: Tensor,  # [B,D,L]
        residual: Optional[Tensor] = None,
        *,
        condition_tensor: Optional[Tensor] = None,  # [B,N,cond_dim]
        cond_indices: Optional[Tensor] = None,  # LongTensor
        inference_params=None,
        Key_weight=None,
        phase_rad_mat=None,
    ):
        """Pass the input through the encoder layer.
        hidden_states: the sequence to the encoder layer (required).
        residual: hidden_states = Mixer(LN(residual))"""
        if not self.fused_add_norm:
            if residual is None:
                residual = hidden_states
            else:
                residual = residual + self.drop_path(hidden_states)

            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            if residual is None:
                hidden_states, residual = fused_add_norm_fn(
                    hidden_states,
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )
            else:
                hidden_states, residual = fused_add_norm_fn(
                    self.drop_path(hidden_states),
                    self.norm.weight,
                    self.norm.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm.eps,
                )

        hidden_states = self.mixer(
            hidden_states, inference_params=inference_params, Key_weight=Key_weight
        )

        # ===== Stage-2: Cross-Attention =====
        if condition_tensor is not None and cond_indices is not None:
            hidden_states, residual = self.cross_attn(
                hidden_states,
                residual,
                condition_tensor,
                cond_indices,
                phase_rad_mat,
                Key_weight,
            )
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


def create_block(
    d_model,
    d_state,
    ssm_cfg=None,
    norm_epsilon=1e-5,
    drop_path=0.0,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
    if_bimamba=False,
    bimamba_type="none",
    if_divide_out=False,
    init_layer_scale=None,
):
    if if_bimamba:
        bimamba_type = "v1"
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    # import ipdb; ipdb.set_trace()

    mixer_cls = partial(
        Mamba,
        d_state=d_state,
        layer_idx=layer_idx,
        bimamba_type=bimamba_type,
        if_divide_out=if_divide_out,
        init_layer_scale=init_layer_scale,
        **ssm_cfg,
        **factory_kwargs,
    )
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = Block(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
        layer_idx=layer_idx,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


def segm_init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        # NOTE conv was left to pytorch default in my original init
        lecun_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)


class VisionMamba(nn.Module):
    def __init__(
        self,
        depth=24,
        embed_dim=256,
        d_state=16,
        ssm_cfg=None,
        drop_path_rate=0.1,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = True,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=True,
        device=None,
        dtype=None,
        if_bidirectional=False,
        final_pool_type="none",
        if_rope=False,
        if_rope_residual=False,
        flip_img_sequences_ratio=-1.0,
        if_bimamba=False,
        bimamba_type="v2",
        if_divide_out=True,
        init_layer_scale=None,
        cond_mask_prob=0.1,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        kwargs.update(factory_kwargs)
        super().__init__()
        self.cond_mask_prob = cond_mask_prob
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.if_bidirectional = if_bidirectional
        self.final_pool_type = final_pool_type
        self.if_rope = if_rope
        self.if_rope_residual = if_rope_residual
        self.flip_img_sequences_ratio = flip_img_sequences_ratio

        self.sig_conv = nn.Conv1d(
            in_channels=embed_dim,
            out_channels=1,
            kernel_size=1,
            bias=False,
            **factory_kwargs,
        )

        self.phase_conv = nn.Conv1d(
            in_channels=2,
            out_channels=embed_dim,
            kernel_size=1,
            bias=False,
            **factory_kwargs,
        )

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

        self.layers = nn.ModuleList(
            [
                create_block(
                    embed_dim,
                    d_state=d_state,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    if_bimamba=if_bimamba,
                    bimamba_type=bimamba_type,
                    drop_path=inter_dpr[i],
                    if_divide_out=if_divide_out,
                    init_layer_scale=init_layer_scale,
                    **factory_kwargs,
                )
                for i in range(depth)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            embed_dim, eps=norm_epsilon, **factory_kwargs
        )

        # Init
        self.apply(partial(_init_weights, n_layer=depth, **(initializer_cfg or {})))

    # ----------------------------------------------------------
    #  inference cache / misc helpers  (unchanged)
    # ----------------------------------------------------------
    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    @torch.jit.ignore
    def no_weight_decay(self):
        return {
            "pos_embed",
            "cls_token",
            "dist_token",
            "cls_token_head",
            "cls_token_tail",
        }

    @torch.jit.ignore()
    def load_pretrained(self, checkpoint_path, prefix=""):
        _load_weights(self, checkpoint_path, prefix)

    # ----------------------------------------------------------
    #  forward
    # ----------------------------------------------------------
    def forward(self, x, text, cond_indices, inference_params=None):
        hidden_states = x  # (B,L,512)
        residual = None

        B, L_total, _ = hidden_states.shape
        K = 4

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        token_feat = hidden_states[:, 0:1, :]  # (B,1,512)  cls
        seq_feat = hidden_states[:, 1:, :]  # (B,L-1,512)

        motion_length = seq_feat.shape[1]
        if motion_length < 1:
            raise ValueError("At least one motion frame is required.")
        padded_length = max(8, ((motion_length + K - 1) // K) * K)
        detection_input = torch.cat(
            [seq_feat, seq_feat[:, -1:].expand(-1, padded_length - motion_length, -1)],
            dim=1,
        )
        keys, key_weight, _ = detect_keyframes_tsdpc(detection_input, K=K)
        keys = [[k for k in video_keys if k < motion_length] for video_keys in keys]
        key_weight = key_weight[:, :, :motion_length].to(hidden_states)

        key_weight = torch.cat(
            [
                torch.ones(B, 1, 1, device=key_weight.device, dtype=key_weight.dtype),
                key_weight,
            ],
            dim=2,
        )  # (B,1,L_total)

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        sig = self.sig_conv(seq_feat.transpose(1, 2)).squeeze(1)  # (B,L-1)

        # ------------------------------------------------------------------
        # 3) build_phase_matrix_acf
        # ------------------------------------------------------------------
        phi_mat, phase_rad_mat, periods, is_periodic = build_phase_matrix_acf(
            seq_feat, keys, sig=sig
        )
        # phi_mat : (B,L-1,2)

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        phase_feat = self.phase_conv(phi_mat.transpose(1, 2))  # (B,512,L-1)
        phase_feat = phase_feat.transpose(1, 2).contiguous()  # (B,L-1,512)

        phase_feat = torch.cat(
            [
                torch.zeros(
                    B,
                    1,
                    phase_feat.size(-1),
                    device=phase_feat.device,
                    dtype=phase_feat.dtype,
                ),
                phase_feat,
            ],
            dim=1,
        )
        # print(phase_feat.shape)                                 # (B,L_total,512)

        hidden_states = hidden_states + phase_feat

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        if not self.if_bidirectional:
            for layer in self.layers:
                if self.if_rope:
                    hidden_states = self.rope(hidden_states)
                    if residual is not None and self.if_rope_residual:
                        residual = self.rope(residual)
                hidden_states, residual = layer(
                    hidden_states,
                    residual,
                    condition_tensor=text,
                    cond_indices=cond_indices,
                    inference_params=inference_params,
                    Key_weight=key_weight,
                    phase_rad_mat=phase_rad_mat,
                )
        else:
            for i in range(len(self.layers) // 2):
                hidden_states_f, residual_f = self.layers[i * 2](
                    hidden_states,
                    residual,
                    inference_params=inference_params,
                    Key_weight=key_weight,
                )
                flipped_kw = key_weight.flip([2])
                hidden_states_b, residual_b = self.layers[i * 2 + 1](
                    hidden_states.flip([1]),
                    None if residual is None else residual.flip([1]),
                    inference_params=inference_params,
                    Key_weight=flipped_kw,
                )
                hidden_states = hidden_states_f + hidden_states_b.flip([1])
                residual = residual_f + residual_b.flip([1])

        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        if not self.fused_add_norm:
            residual = (
                hidden_states if residual is None else residual + self.drop_path(hidden_states)
            )
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        return hidden_states  # (B,L_total,512)
