from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv


class GCNAutoencoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float = 0.2,
        decoder_type: str = "mlp",
    ) -> None:
        super().__init__()
        decoder_type = decoder_type.lower()
        if decoder_type not in {"mlp", "gcn"}:
            raise ValueError(f"Unsupported decoder_type: {decoder_type}")

        self.encoder_in = GCNConv(in_dim, hidden_dim)
        self.encoder_out = GCNConv(hidden_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.decoder_type = decoder_type

        if self.decoder_type == "mlp":
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, in_dim),
            )
        else:
            self.decoder_in = GCNConv(latent_dim, hidden_dim)
            self.decoder_out = GCNConv(hidden_dim, in_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_in(x, edge_index)
        hidden = torch.relu(hidden)
        hidden = self.dropout(hidden)
        latent = self.encoder_out(hidden, edge_index)
        latent = torch.relu(latent)

        if self.decoder_type == "mlp":
            reconstruction = self.decoder(latent)
        else:
            decoded = self.decoder_in(latent, edge_index)
            decoded = torch.relu(decoded)
            decoded = self.dropout(decoded)
            reconstruction = self.decoder_out(decoded, edge_index)

        return reconstruction, latent
