# models/s4_encoder.py
# Scan-only S4 Encoder (Diagonal + Low-Rank, HiPPO-inspired)


import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# HiPPO-inspired diagonal initialization (negative spectrum)
# ------------------------------------------------------------
def hippo_diag_init(N, clamp=0.98):
    """
    HiPPO-LegS inspired negative diagonal spectrum.
    Returns real negative values.
    """
    n = torch.arange(N, dtype=torch.float32)
    # Rough Legendre-like decay
    diag = -(n + 1.0)
    diag = diag / diag.abs().max()
    diag = clamp * diag
    return diag


# ------------------------------------------------------------
# Core S4 Cell: Diagonal + Low-Rank SSM
# ------------------------------------------------------------
class S4Cell(nn.Module):
    """
    Single S4 layer using Diagonal + Low-Rank parameterization.
    Scan-based recurrence:
        x_{t+1} = (Lambda + P Q^T) x_t + B u_t
        y_t     = C x_t
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        rank=8,
        clamp=0.98,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.rank = rank

        # ---- Diagonal Lambda (negative spectrum) ----
        diag = hippo_diag_init(hidden_dim, clamp=clamp)
        self.log_lambda = nn.Parameter(torch.log(-diag))  # store log(|lambda|)

        # ---- Low-rank correction P Q^T ----
        self.P = nn.Parameter(torch.randn(hidden_dim, rank) * 0.02)
        self.Q = nn.Parameter(torch.randn(hidden_dim, rank) * 0.02)

        # ---- Input / Output projections ----
        self.B = nn.Linear(input_dim, hidden_dim, bias=False)
        self.C = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.B.weight)
        nn.init.xavier_uniform_(self.C.weight)

    def forward(self, u):
        """
        u: [B, T, input_dim]
        return: [B, T, hidden_dim]
        """
        B, T, _ = u.shape
        device = u.device

        # Recover diagonal Lambda (negative)
        Lambda = -torch.exp(self.log_lambda)  # [H]

        # Initial state
        x = torch.zeros(B, self.hidden_dim, device=device)
        outputs = []

        for t in range(T):
            u_t = u[:, t]                         # [B, input_dim]
            Bu = self.B(u_t)                      # [B, H]

            # Low-rank term: (P Q^T) x
            QTx = torch.matmul(x, self.Q)         # [B, r]
            PQTx = torch.matmul(QTx, self.P.T)    # [B, H]

            x = Lambda * x + PQTx + Bu             # recurrence
            y = self.C(x)
            outputs.append(y)

        return torch.stack(outputs, dim=1)        # [B, T, H]


# ------------------------------------------------------------
# Multi-layer S4 Encoder
# ------------------------------------------------------------
class S4Encoder(nn.Module):
    """
    Stack of S4 layers with residual + normalization.
    Used as sequence encoder -> pooled embedding.
    """

    def __init__(self, seq_len, config):
        super().__init__()

        self.seq_len = seq_len
        self.input_dim = int(config["input_dim"])
        self.embed_dim = int(config["embed_dim"])
        self.hidden_dim = int(config.get("ssm_hidden", 64))
        self.num_layers = int(config.get("ssm_layers", 2))
        self.rank = int(config.get("s4_rank", 8))
        print(f"rank={self.rank}")
        self.clamp = float(config.get("clamp_diagonal", 0.98))

        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)

        self.layers = nn.ModuleList([
            S4Cell(
                input_dim=self.hidden_dim,
                hidden_dim=self.hidden_dim,
                rank=self.rank,
                clamp=self.clamp
            )
            for _ in range(self.num_layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim)
            for _ in range(self.num_layers)
        ])

        self.output_proj = nn.Linear(self.hidden_dim, self.embed_dim)

    def forward(self, obs_seq):
        """
        obs_seq: [B, T, obs_dim]
        return:  [B, embed_dim]
        """
        assert obs_seq.dim() == 3, "Expected [B, T, obs_dim]"

        x = self.input_proj(obs_seq)  # [B, T, H]

        for layer, norm in zip(self.layers, self.norms):
            residual = x
            x = layer(x)
            x = norm(x + residual)

        # Use last time step (RL-friendly)
        x_last = x[:, -1]
        out = self.output_proj(x_last)
        return out
