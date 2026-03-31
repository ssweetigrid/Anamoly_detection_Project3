"""Transformer VAE used by project2 anomaly detection (matches saved checkpoints)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class TransformerVAE(nn.Module):
    def __init__(self, seq_len: int = 16, input_dim: int = 512, latent_dim: int = 128):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        enc_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=8,
            dim_feedforward=2048,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_logvar = nn.Linear(input_dim, latent_dim)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=8,
            dim_feedforward=2048,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=2)
        self.output_layer = nn.Linear(latent_dim, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        pooled = h.mean(dim=1)
        return self.fc_mu(pooled), self.fc_logvar(pooled)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z.unsqueeze(1).expand(-1, self.seq_len, -1)
        d = self.decoder(z)
        return self.output_layer(d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def reconstruct_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: decode(mu) for stable reconstruction errors."""
        mu, _ = self.encode(x)
        return self.decode(mu)


def load_vae_checkpoint(
    path: Path | str,
    *,
    device: torch.device,
) -> tuple[TransformerVAE, dict]:
    path = Path(path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    window = int(ckpt.get("window", 16))
    model = TransformerVAE(seq_len=window, input_dim=512, latent_dim=128)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    meta = {
        "window": window,
        "fps": int(ckpt.get("fps", 5)),
        "auc": float(ckpt.get("auc", 0.0)),
        "path": str(path),
    }
    return model, meta


def load_thresholds(path: Path | str) -> dict[str, float]:
    import numpy as np

    arr = np.load(path, allow_pickle=True)
    d = arr.item() if hasattr(arr, "item") and arr.shape == () else arr
    return {str(k): float(v) for k, v in dict(d).items()}
