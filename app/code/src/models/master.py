"""MASTER architecture with optional PyTorch implementation."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class MASTER(nn.Module):
        """Compact MASTER-like temporal encoder."""

        def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
            super().__init__()
            self.proj = nn.Linear(input_dim, d_model)
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, 1)

        def forward(self, x):
            hidden = self.encoder(self.proj(x))
            return self.head(hidden[:, -1]).squeeze(-1)

else:

    class MASTER:  # type: ignore[no-redef]
        """Placeholder that explains the missing runtime dependency."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch is required to instantiate MASTER")
