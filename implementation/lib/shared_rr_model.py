from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


N_FEATURES = 9


def row_normalize(a: torch.Tensor) -> torch.Tensor:
    degree = a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return a / degree


class SharedGraphEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.linear1 = nn.Linear(N_FEATURES, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        a_norm = row_normalize(a)

        h = torch.bmm(a_norm, x)
        h = self.linear1(h)
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.dropout(h)

        h = torch.bmm(a_norm, h)
        h = self.linear2(h)
        h = self.norm2(h)
        h = F.gelu(h)
        h = self.dropout(h)

        return h


class SharedRetrieveResetModel(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.encoder = SharedGraphEncoder(
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.node_update = nn.GRUCell(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.hidden_dim = hidden_dim

    def readout(self, node_state: torch.Tensor) -> torch.Tensor:
        graph_state = node_state.mean(dim=0)
        return self.head(graph_state).squeeze(-1)

    def forward_sequence_with_states(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Returns:
            node_evidence:      [T, N, H]
            reset_state:        [T, N, H]
            retrieve_state:     [T, N, H]
            reset_logits:       [T]
            retrieve_logits:    [T]
        """
        evidence = self.encoder(x, a)

        n_nodes = evidence.shape[1]
        device = evidence.device
        dtype = evidence.dtype

        retrieve_state_t = torch.zeros(
            n_nodes,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )

        zero_memory = torch.zeros_like(retrieve_state_t)

        reset_states = []
        retrieve_states = []
        reset_logits = []
        retrieve_logits = []

        for t in range(evidence.shape[0]):
            reset_state_t = self.node_update(
                evidence[t],
                zero_memory,
            )

            retrieve_state_t = self.node_update(
                evidence[t],
                retrieve_state_t,
            )

            reset_states.append(reset_state_t)
            retrieve_states.append(retrieve_state_t)

            reset_logits.append(self.readout(reset_state_t))
            retrieve_logits.append(self.readout(retrieve_state_t))

        return (
            evidence,
            torch.stack(reset_states),
            torch.stack(retrieve_states),
            torch.stack(reset_logits),
            torch.stack(retrieve_logits),
        )
