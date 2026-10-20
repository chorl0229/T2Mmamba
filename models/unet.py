# Portions derived from Vision Mamba and timm.
# Copyright (c) 2015-present, Facebook, Inc. All rights reserved.
# See THIRD_PARTY_NOTICES.md for retained upstream license terms.
"""Text-conditioned motion denoiser with checkpoint-compatible module names."""

import numpy as np
import torch
from torch import nn
import clip
from .mamba_block import VisionMamba


class T2MUnet(nn.Module):
    def __init__(
        self,
        input_feats=251,
        base_dim=128,
        dim_mults=(1, 2, 2, 2),
        dims=None,
        adagn=True,
        zero=True,
        dropout=0.1,
        no_eff=False,
        time_dim=512,
        latent_dim=256,
        cond_mask_prob=0.1,
        clip_dim=512,
        clip_version="ViT-B/32",
        text_latent_dim=256,
        text_ff_size=2048,
        text_num_heads=4,
        activation="gelu",
        num_text_layers=4,
        clip_model=None,
    ):
        super().__init__()
        self.input_feats = input_feats
        self.num_layers = 8
        self.latent_dim = 512
        self.dropout = 0.1
        self.clip_dim = 512
        self.cond_mask_prob = cond_mask_prob
        self.input_dim = input_feats

        self.sequence_pos_encoder = PositionalEncoding(self.latent_dim, self.dropout)
        self.input_process = InputProcess(self.input_dim, self.latent_dim)

        self.seqTransEncoder = VisionMamba(
            embed_dim=self.latent_dim,
            depth=6,
            d_state=16,
            ssm_ratio=2.0,
            expansion_ratio=2.0,
            norm_epsilon=1e-5,
            rms_norm=True,
            if_bidirectional=False,
            fused_add_norm=False,
            if_divide_out=True,
            bimamba_type="v2",
        )

        textTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=self.latent_dim,
            nhead=4,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
        )
        self.textTransEncoder = nn.TransformerEncoder(textTransEncoderLayer, num_layers=4)
        self.text_ln = nn.LayerNorm(self.latent_dim)
        self.embed_timestep = TimestepEmbedder(self.latent_dim, self.sequence_pos_encoder)

        self.embed_text = nn.Linear(self.clip_dim, self.latent_dim)
        self.clip_version = "ViT-B/32"
        self.clip_model = (
            clip_model if clip_model is not None else self.load_and_freeze_clip(clip_version)
        )
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)

        self.output_process = OutputProcess(self.input_dim, self.latent_dim)

    def parameters_wo_clip(self):
        return [p for name, p in self.named_parameters() if not name.startswith("clip_model.")]

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(
            clip_version, device="cpu", jit=False
        )  # Must set jit=False for training
        clip.model.convert_weights(
            clip_model
        )  # Actually this line is unnecessary since clip by default already on float16

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def encode_text(self, raw_text):
        # raw_text - list (batch_size length) of strings with input text prompts
        device = next(self.parameters()).device
        max_text_len = 20  # Specific hardcoding for humanml dataset
        if max_text_len is not None:
            default_context_length = 77
            context_length = max_text_len + 2  # start_token + 20 + end_token
            assert context_length < default_context_length
            texts = clip.tokenize(raw_text, context_length=context_length, truncate=True).to(
                device
            )  # [bs, context_length] # if n_tokens > context_length -> will truncate
            # print('texts', texts.shape)
            zero_pad = torch.zeros(
                [texts.shape[0], default_context_length - context_length],
                dtype=texts.dtype,
                device=texts.device,
            )
            texts = torch.cat([texts, zero_pad], dim=1)
            # print('texts after pad', texts.shape, texts)
        else:
            texts = clip.tokenize(raw_text, truncate=True).to(
                device
            )  # [bs, context_length] # if n_tokens > 77 -> will truncate
        return self.clip_model.encode_text(texts).float()

    def mask_cond(self, bs, force_mask=False):
        """
        mask motion condition , return contitional motion index in the batch
        """
        if force_mask:
            cond_indices = torch.empty(0)
        elif self.training and self.cond_mask_prob > 0.0:
            mask = torch.bernoulli(
                torch.ones(
                    bs,
                )
                * self.cond_mask_prob
            )  # 1-> use null_cond, 0-> use real cond
            mask = 1.0 - mask
            cond_indices = torch.nonzero(mask).squeeze(-1)
        else:
            cond_indices = torch.arange(bs)

        return cond_indices

    def forward(self, x, timesteps, text=None, uncond=False, enc_text=None):
        """
        x: [batch_size, njoints, nfeats, max_frames], denoted x_t in the paper
        timesteps: [batch_size] (int)
        """

        emb = self.embed_timestep(timesteps)  # [bs , 1, d]
        x = self.input_process(x)  # [B, L, D]
        if enc_text is None:  # caching option
            enc_text = self.encode_text(text)
        text = self.embed_text(enc_text.to(self.embed_text.weight.dtype)).unsqueeze(1)
        cond_indices = self.mask_cond(x.shape[0], force_mask=uncond)
        # adding the timestep embed
        xseq = torch.cat((emb, x), axis=1)  # [ bs, seqlen+1, d]
        xseq = xseq.permute(1, 0, 2)
        xseq = self.sequence_pos_encoder(xseq)
        xseq = xseq.permute(1, 0, 2)
        output = self.seqTransEncoder.forward(xseq, text, cond_indices)
        output = output[:, 1:, :]
        # print(output.shape)
        output = self.output_process(output)  # [bs, nframes, nfeats]
        return output

    def forward_with_cfg(self, x, timesteps, text=None, enc_text=None, cfg_scale=3.5):
        """Predict clean motion with classifier-free guidance. Conditional and unconditional samples share the same noisy input and timestep; only the first half receives PDCAM text conditioning."""
        batch_size = x.shape[0]
        x = self.input_process(x)  # [B, L, D]
        emb = self.embed_timestep(timesteps)  # [bs , 1, d]

        if enc_text is None:  # caching option
            enc_text = self.encode_text(text)

        text = self.embed_text(enc_text.to(self.embed_text.weight.dtype)).unsqueeze(1)
        cond_indices = self.mask_cond(x.shape[0])

        emb_cond = emb

        # adding the timestep embed
        x_with_cond = torch.cat((emb_cond, x), axis=1)  # [ bs, seqlen+1, d]
        x_with_cond = x_with_cond.permute(1, 0, 2)
        x_with_cond = self.sequence_pos_encoder(x_with_cond)
        x_with_cond = x_with_cond.permute(1, 0, 2)

        combined_x = torch.cat((x_with_cond, x_with_cond), dim=0)

        output = self.seqTransEncoder.forward(combined_x, text, cond_indices)
        output = output[:, 1:, :]
        # print(output.shape)
        out_cond, out_uncond = torch.split(output, len(output) // 2, dim=0)

        return self.output_process(out_uncond + (cfg_scale * (out_cond - out_uncond)))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer("pe", pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[: x.shape[0], :]
        return self.dropout(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim, sequence_pos_encoder):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        time_embed_dim = self.latent_dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps):
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps])


class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        x = self.poseEmbedding(x)
        return x


class OutputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()

        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseFinal = nn.Linear(self.latent_dim, self.input_feats)

    def forward(self, output):
        output = self.poseFinal(output)
        return output


if __name__ == "__main__":
    device = "cuda:0"
    n_feats = 263
    num_frames = 196
    text_latent_dim = 256
    dim_mults = [2, 2, 2, 2]
    base_dim = 512
    model = T2MUnet(
        latent_dim=512,
        dropout=0.1,
        ablation=None,
        activation="gelu",
        clip_dim=512,
        clip_version="ViT-B/32",
        num_layers=12,
    )

    model = model.to(device)
    dtype = torch.float32
    bs = 1
    x = torch.rand((bs, 196, 263), dtype=dtype).to(device)
    timesteps = torch.randint(low=0, high=1000, size=(bs,)).to(device)
    y = ["A man jumps to his left." for i in range(bs)]
    length = torch.randint(low=20, high=196, size=(bs,)).to(device)

    out = model(x, timesteps, text=y)
    # print(out.shape)
    model.eval()
    out = model.forward_with_cfg(x, timesteps, text=y)
