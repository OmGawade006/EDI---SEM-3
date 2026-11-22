"""Alignment heads trained on frozen-encoder features (SPEC section 7.3).

* :class:`ProjectionHead`  D -> 512 -> 256 (GELU, dropout 0.1), L2-normalised output; the input is
  standardised with train-split statistics stored as buffers (checkpoints are self-contained).
* :class:`LabelHead`       shared linear 256 -> 19 multi-label classifier on the embeddings.
* :func:`same_location_mask` / :func:`info_nce` / :func:`alignment_loss`
  symmetric InfoNCE with a false-negative mask (in-batch pairs <= 1.3 km apart are not negatives)
  + lambda * BCE; patches with null labels are excluded from the BCE term only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

EARTH_RADIUS_KM = 6371.0088
SAME_LOCATION_KM = 1.3
NEG_FILL = -1e4  # masked logits (finite so the loss never becomes NaN)


@dataclass(frozen=True)
class HeadConfig:
    in_dim: int = 768
    hidden_dim: int = 512
    out_dim: int = 256
    dropout: float = 0.1
    n_classes: int = 19
    init_temperature: float = 0.07

    def to_dict(self) -> dict:
        return asdict(self)


class ProjectionHead(nn.Module):
    """MLP D -> hidden -> out with GELU + dropout and L2-normalised output."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
        )

    def set_input_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.in_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.in_std.copy_(torch.as_tensor(np.maximum(std, 1e-6), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net((x - self.in_mean) / self.in_std), dim=-1)


class LabelHead(nn.Module):
    """Shared multi-label classifier on 256-d embeddings; returns logits."""

    def __init__(self, in_dim: int = 256, n_classes: int = 19) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class AlignmentModel(nn.Module):
    """Two projection heads (S1, S2), one label head and a learnable temperature."""

    def __init__(self, cfg: HeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HeadConfig()
        c = self.cfg
        self.head_s1 = ProjectionHead(c.in_dim, c.hidden_dim, c.out_dim, c.dropout)
        self.head_s2 = ProjectionHead(c.in_dim, c.hidden_dim, c.out_dim, c.dropout)
        self.label_head = LabelHead(c.out_dim, c.n_classes)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / c.init_temperature)))

    @property
    def logit_scale(self) -> torch.Tensor:
        # clamp as in CLIP: temperature never below 0.01
        return self.log_scale.exp().clamp(max=100.0)

    @property
    def temperature(self) -> float:
        return float(1.0 / self.logit_scale.item())

    def head(self, modality: str) -> ProjectionHead:
        return self.head_s1 if modality == "s1" else self.head_s2

    def encode(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        return self.head(modality)(x)

    @torch.no_grad()
    def embed_numpy(self, modality: str, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Eval-mode embeddings (float32, L2-normalised) for a feature matrix."""
        was_training = self.training
        self.eval()
        out = [
            self.encode(modality, torch.as_tensor(x[i: i + batch_size], dtype=torch.float32)).numpy()
            for i in range(0, len(x), batch_size)
        ]
        self.train(was_training)
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.cfg.out_dim), np.float32)

    @torch.no_grad()
    def label_probs_numpy(self, z: np.ndarray) -> np.ndarray:
        was_training = self.training
        self.eval()
        p = torch.sigmoid(self.label_head(torch.as_tensor(z, dtype=torch.float32))).numpy()
        self.train(was_training)
        return p.astype(np.float32)


# ---------------------------------------------------------------- loss
def same_location_mask(lat: torch.Tensor, lon: torch.Tensor, threshold_km: float = SAME_LOCATION_KM) -> torch.Tensor:
    """(B, B) bool: True where two batch items are <= ``threshold_km`` apart (haversine). Diagonal is True."""
    la, lo = torch.deg2rad(lat.double()), torch.deg2rad(lon.double())
    dphi = la[:, None] - la[None, :]
    dlmb = lo[:, None] - lo[None, :]
    a = torch.sin(dphi / 2) ** 2 + torch.cos(la)[:, None] * torch.cos(la)[None, :] * torch.sin(dlmb / 2) ** 2
    d = 2 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(a.clamp(0.0, 1.0)))
    return d <= threshold_km


def info_nce(
    z1: torch.Tensor, z2: torch.Tensor, logit_scale: torch.Tensor, false_neg: torch.Tensor | None = None
) -> torch.Tensor:
    """Symmetric InfoNCE over matched rows of ``z1``/``z2`` (both L2-normalised).

    ``false_neg`` (B, B) bool: off-diagonal True entries are removed from the denominators (same-location
    pairs are not negatives). Diagonal entries (the true positives) are always kept."""
    logits = logit_scale * z1 @ z2.t()
    if false_neg is not None:
        eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(false_neg & ~eye, NEG_FILL)
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def alignment_loss(
    model: AlignmentModel,
    x1: torch.Tensor,
    x2: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    y: torch.Tensor,
    y_mask: torch.Tensor,
    bce_weight: float = 0.5,
    use_false_negative_mask: bool = True,
) -> dict[str, torch.Tensor]:
    """Total loss = InfoNCE + ``bce_weight`` * BCE(label_head(z1), y) + BCE(label_head(z2), y) averaged.

    ``y`` (B, 19) multi-hot, ``y_mask`` (B,) bool: False rows (null labels) are excluded from BCE only."""
    z1, z2 = model.encode("s1", x1), model.encode("s2", x2)
    fn = same_location_mask(lat, lon) if use_false_negative_mask else None
    nce = info_nce(z1, z2, model.logit_scale, fn)
    if bool(y_mask.any()):
        m = y_mask.bool()
        bce = 0.5 * (
            F.binary_cross_entropy_with_logits(model.label_head(z1[m]), y[m])
            + F.binary_cross_entropy_with_logits(model.label_head(z2[m]), y[m])
        )
    else:
        bce = nce.new_zeros(())
    return {"loss": nce + bce_weight * bce, "nce": nce, "bce": bce}
