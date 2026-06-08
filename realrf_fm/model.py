from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RealRFFMOutput:
    loss: torch.Tensor
    raw_recon_loss: torch.Tensor
    spec_recon_loss: torch.Tensor
    contrastive_loss: torch.Tensor
    embedding: torch.Tensor


class RealRFFM(nn.Module):
    def __init__(
        self,
        signal_length: int,
        embed_dim: int = 256,
        raw_patch_size: int = 16,
        depth: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        mask_ratio: float = 0.35,
        spec_n_fft: int = 128,
        spec_hop_length: int = 32,
        spec_patch: tuple[int, int] = (8, 4),
        projection_dim: int = 128,
    ):
        super().__init__()
        self.signal_length = signal_length
        self.embed_dim = embed_dim
        self.raw_patch_size = raw_patch_size
        self.mask_ratio = mask_ratio
        self.spec_n_fft = spec_n_fft
        self.spec_hop_length = spec_hop_length
        self.spec_patch = spec_patch
        self.raw_patch_dim = 2 * raw_patch_size
        self.spec_patch_dim = spec_patch[0] * spec_patch[1]

        self.raw_in = nn.Linear(self.raw_patch_dim, embed_dim)
        self.spec_in = nn.Linear(self.spec_patch_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.raw_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.spec_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.raw_recon = nn.Linear(embed_dim, self.raw_patch_dim)
        self.spec_recon = nn.Linear(embed_dim, self.spec_patch_dim)
        self.raw_projector = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, projection_dim))
        self.spec_projector = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, projection_dim))
        self.fusion = nn.Sequential(nn.LayerNorm(embed_dim * 2), nn.Linear(embed_dim * 2, embed_dim), nn.GELU())
        self.raw_pos = nn.Parameter(torch.zeros(1, math.ceil(signal_length / raw_patch_size), embed_dim))
        nn.init.trunc_normal_(self.raw_pos, std=0.02)

    def forward(self, iq: torch.Tensor) -> RealRFFMOutput:
        raw_patches = self.raw_patchify(iq)
        spec = self.spectrogram(iq)
        spec_patches = self.spec_patchify(spec)
        raw_encoded, raw_ids_mask = self._encode_masked(raw_patches, self.raw_in, self.raw_encoder, self.raw_pos)
        spec_encoded, spec_ids_mask = self._encode_masked(spec_patches, self.spec_in, self.spec_encoder, None)

        raw_pred = self.raw_recon(raw_encoded)
        spec_pred = self.spec_recon(spec_encoded)
        raw_loss = masked_mse(raw_pred, raw_patches, raw_ids_mask)
        spec_loss = masked_mse(spec_pred, spec_patches, spec_ids_mask)
        raw_embed = raw_encoded.mean(dim=1)
        spec_embed = spec_encoded.mean(dim=1)
        contrastive = nt_xent(self.raw_projector(raw_embed), self.spec_projector(spec_embed))
        embedding = self.fusion(torch.cat([raw_embed, spec_embed], dim=-1))
        loss = raw_loss + spec_loss + 0.2 * contrastive
        return RealRFFMOutput(loss, raw_loss, spec_loss, contrastive, embedding)

    def embed(self, iq: torch.Tensor) -> torch.Tensor:
        raw_patches = self.raw_patchify(iq)
        spec_patches = self.spec_patchify(self.spectrogram(iq))
        raw_tokens = self.raw_in(raw_patches) + self.raw_pos[:, : raw_patches.shape[1]]
        spec_tokens = self.spec_in(spec_patches)
        raw_embed = self.raw_encoder(raw_tokens).mean(dim=1)
        spec_embed = self.spec_encoder(spec_tokens).mean(dim=1)
        return self.fusion(torch.cat([raw_embed, spec_embed], dim=-1))

    def raw_patchify(self, iq: torch.Tensor) -> torch.Tensor:
        bsz, channels, length = iq.shape
        if channels != 2:
            raise ValueError(f"Expected IQ input [B, 2, L], got {tuple(iq.shape)}")
        pad = (-length) % self.raw_patch_size
        if pad:
            iq = F.pad(iq, (0, pad))
        patches = iq.unfold(dimension=2, size=self.raw_patch_size, step=self.raw_patch_size)
        patches = patches.permute(0, 2, 1, 3).reshape(bsz, -1, self.raw_patch_dim)
        return patches

    def spectrogram(self, iq: torch.Tensor) -> torch.Tensor:
        iq_float = iq.float()
        complex_iq = torch.complex(iq_float[:, 0], iq_float[:, 1])
        window = torch.hann_window(self.spec_n_fft, device=iq.device, dtype=iq_float.dtype)
        stft = torch.stft(
            complex_iq,
            n_fft=self.spec_n_fft,
            hop_length=self.spec_hop_length,
            window=window,
            return_complex=True,
            center=True,
        )
        magnitude = torch.log1p(torch.abs(stft)).unsqueeze(1)
        return magnitude

    def spec_patchify(self, spec: torch.Tensor) -> torch.Tensor:
        patch_f, patch_t = self.spec_patch
        _, _, freq, time = spec.shape
        pad_f = (-freq) % patch_f
        pad_t = (-time) % patch_t
        if pad_f or pad_t:
            spec = F.pad(spec, (0, pad_t, 0, pad_f))
        patches = F.unfold(spec, kernel_size=self.spec_patch, stride=self.spec_patch)
        return patches.transpose(1, 2)

    def _encode_masked(self, patches, input_layer, encoder, pos):
        tokens = input_layer(patches)
        if pos is not None:
            tokens = tokens + pos[:, : tokens.shape[1]]
        ids_mask = random_mask_indices(tokens.shape[0], tokens.shape[1], self.mask_ratio, tokens.device)
        visible_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        visible_mask.scatter_(1, ids_mask, False)
        masked_tokens = tokens.masked_fill(~visible_mask.unsqueeze(-1), 0.0)
        return encoder(masked_tokens), ids_mask


class RealRFClassifier(nn.Module):
    def __init__(self, backbone: RealRFFM, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.embed(iq))


def random_mask_indices(batch_size: int, seq_len: int, mask_ratio: float, device) -> torch.Tensor:
    mask_count = max(1, min(seq_len - 1, int(round(seq_len * mask_ratio)))) if seq_len > 1 else 0
    if mask_count == 0:
        return torch.empty(batch_size, 0, dtype=torch.long, device=device)
    scores = torch.rand(batch_size, seq_len, device=device)
    return torch.argsort(scores, dim=1)[:, :mask_count]


def masked_mse(pred: torch.Tensor, target: torch.Tensor, ids_mask: torch.Tensor) -> torch.Tensor:
    if ids_mask.numel() == 0:
        return F.mse_loss(pred, target)
    batch_index = torch.arange(pred.shape[0], device=pred.device).unsqueeze(1).expand_as(ids_mask)
    return F.mse_loss(pred[batch_index, ids_mask], target[batch_index, ids_mask])


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z1.shape[0] < 2:
        return z1.new_tensor(0.0)
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
