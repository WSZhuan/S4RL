# models/s4.py
# S4 implementation (conv1d_direct)
# Diagonal + low-rank A = diag(Lambda) + P Q^T
# HiPPO-inspired negative diagonal initialization
# Always uses time-domain kernel C A^k B and conv1d

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# HiPPO-inspired diagonal initialization
# ---------------------------
def hippo_diag_init(N, clamp=0.98, dtype=torch.float32, device=None):
    """
    HiPPO-LegS style rough negative spectrum for diagonal entries.
    Returns a 1D tensor of length N with values in (-clamp, 0).
    This is a heuristic initialization that biases eigenvalues to be negative,
    encouraging stable decays.
    """
    if device is None:
        device = torch.device('cpu')
    n = torch.arange(N, dtype=dtype, device=device)
    # simple Legendre-like decay heuristic (monotonic negative)
    diag = -(n + 1.0)
    diag = diag / diag.abs().max()
    diag = diag * float(clamp)
    return diag


# ---------------------------
# Core S4 cell (diagonal + low-rank)
# ---------------------------
class S4Cell(nn.Module):
    """
    Single S4 block using diagonal + low-rank parameterization for A:
        A = diag(Lambda) + P @ Q^T
    Input/output maps:
        B : input_dim -> hidden_dim   (nn.Linear)
        C : hidden_dim -> readout_dim (nn.Linear)
    Kernel computation:
        K_k = C @ A^k @ B   for k = 0..N-1
    This class provides `compute_conv_kernel` that returns kernels usable by conv1d.
    """

    def __init__(self,
                 input_dim,
                 hidden_dim,
                 rank=8,
                 readout_dim=None,
                 clamp_diagonal=0.98,
                 init_std=0.02):
        """
        Args:
            input_dim: dimensionality of the per-step input fed into this S4 block.
            hidden_dim: internal state dimension H.
            rank: low-rank factorization rank r.
            readout_dim: output/readout dimension (if None, defaults to hidden_dim).
            clamp_diagonal: scalar in (0,1] controlling magnitude of diagonal init.
            init_std: stddev for small random initializations of P, Q.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.clamp_diagonal = float(clamp_diagonal)

        if readout_dim is None:
            readout_dim = self.hidden_dim
        self.readout_dim = int(readout_dim)

        # ---- diagonal Lambda: store as log(|lambda|) of negative values ----
        # create initial negative diag and store log(|lambda|) so that
        # Lambda = -exp(log_lambda) is negative.
        diag0 = hippo_diag_init(self.hidden_dim, clamp=self.clamp_diagonal)
        # save as parameter for learning its magnitude (use log of abs)
        # ensure positivity for exp by storing log(-diag0)
        # diag0 are negative, so -diag0 is positive
        init_log = torch.log((-diag0).clamp_min(1e-8))
        self.log_lambda = nn.Parameter(init_log.clone())

        # ---- low-rank factors P, Q  (H x r) ----
        self.P = nn.Parameter(torch.randn(self.hidden_dim, self.rank) * init_std)
        self.Q = nn.Parameter(torch.randn(self.hidden_dim, self.rank) * init_std)

        # ---- input and readout linear maps ----
        # We implement B as Linear(input_dim -> hidden_dim), but keep weight shape [hidden_dim, input_dim]
        self.B = nn.Linear(self.input_dim, self.hidden_dim, bias=False)
        # C: maps hidden -> readout_dim (often readout_dim == hidden_dim)
        self.C = nn.Linear(self.hidden_dim, self.readout_dim, bias=False)

        # Optional residual-from-input components (res_proj/res_norm/res_scale)
        # Provide them here for parity with other SSM implementations
        if self.input_dim == self.readout_dim:
            self.res_proj = None
        else:
            self.res_proj = nn.Linear(self.input_dim, self.readout_dim, bias=False)
        self.res_norm = nn.LayerNorm(self.readout_dim)
        self.res_scale = nn.Parameter(torch.tensor(0.1))  # start with 0 for stable init

        # optional state normalization (for s_final)
        self.state_norm = nn.LayerNorm(self.hidden_dim)

        self.reset_parameters()

    def reset_parameters(self):
        # initialize B and C reasonably
        nn.init.xavier_uniform_(self.B.weight)
        nn.init.xavier_uniform_(self.C.weight)
        if self.res_proj is not None:
            nn.init.xavier_uniform_(self.res_proj.weight)

    def stable_A_mul(self, s):
        """
        Compute A @ s in a numerically stable, low-rank manner.
        Here A = diag(Lambda) + P Q^T.
        s: [B, H]
        returns: [B, H]
        """
        # Lambda: negative diagonal entries
        Lambda = -torch.exp(self.log_lambda)  # [H]
        diag_term = s * Lambda.view(1, -1)    # element-wise multiply [B,H]

        # low-rank term: (s @ Q) -> [B, r], then (.. @ P^T) -> [B, H]
        v = torch.matmul(s, self.Q)           # [B, r]
        low = torch.matmul(v, self.P.t())     # [B, H]
        return diag_term + low

    def forward(self, u):
        """
        Sequential recurrence (scan). Provided for reference/compatibility but user code
        will typically use compute_conv_kernel + conv1d path (faster on GPU).
        Args:
            u: [B, T, input_dim]
        Returns:
            y_seq: [B, T, readout_dim]
        """
        Bsz, T, _ = u.shape
        device = u.device
        dtype = u.dtype

        x = torch.zeros(Bsz, self.hidden_dim, device=device, dtype=dtype)
        outputs = []
        for t in range(T):
            u_t = u[:, t, :]                  # [B, input_dim]
            Bu = self.B(u_t)                  # [B, H]
            # A x
            QTx = torch.matmul(x, self.Q)     # [B, r]
            PQTx = torch.matmul(QTx, self.P.t())  # [B, H]
            Lambda = -torch.exp(self.log_lambda)   # [H]
            x = Lambda.view(1, -1) * x + PQTx + Bu
            y = self.C(x)                     # [B, readout_dim]
            # residual-from-input
            if self.res_proj is None:
                skip = u_t
            else:
                skip = self.res_proj(u_t)
            skip = self.res_norm(skip)
            y = y + (self.res_scale * skip)
            outputs.append(y.unsqueeze(1))
        y_seq = torch.cat(outputs, dim=1)       # [B, T, readout_dim]
        return y_seq

    def compute_conv_kernel(self, N, device=None, dtype=None):
        """
        Precompute impulse response kernels up to length N:
            p_0 = B
            p_{k+1} = A @ p_k  (where p_k is [H, in])
            kernel[k] = C @ p_k  (shape [readout_dim, input_dim])
        Returns:
            kernels: Tensor [readout_dim, input_dim, N]  (suitable for conv1d weight)
            p_list: list length N of p_k (each [H, input_dim]) -- useful to compute final state.
        Notes:
            - All returned tensors are on 'device' and dtype 'dtype' if provided.
            - This uses parameters (log_lambda, P, Q, B.weight, C.weight) and therefore gradients
              backpropagate to those parameters when kernels are used for conv computations.
        """
        if device is None:
            device = self.log_lambda.device
        if dtype is None:
            dtype = self.log_lambda.dtype

        # B_mat: [H, in]
        B_mat = self.B.weight.detach().to(device=device, dtype=dtype).clone()  # [H, in]
        C_mat = self.C.weight.detach().to(device=device, dtype=dtype).clone()  # [readout, H]

        # parameters for recurrence
        a = (-torch.exp(self.log_lambda)).to(device=device, dtype=dtype)  # [H] negative diag
        P = self.P.to(device=device, dtype=dtype)  # [H, r]
        Q = self.Q.to(device=device, dtype=dtype)  # [H, r]

        # compute p_k sequence: p_0 = B, p_{k+1} = A @ p_k
        p_k = B_mat  # [H, in]
        p_list = [p_k]
        Qt = Q.t()  # [r, H]

        for _k in range(1, N):
            # diag part
            diag_term = a.view(-1, 1) * p_k  # [H, in]
            # low-rank part: P @ (Q^T @ p_k)
            vt_pk = torch.matmul(Qt, p_k)   # [r, in]
            low = torch.matmul(P, vt_pk)    # [H, in]
            p_k = diag_term + low
            p_list.append(p_k)

        # build kernels: K_k = C @ p_k  -> [readout, in]
        kernels = torch.stack([torch.matmul(C_mat, pk) for pk in p_list], dim=2)  # [readout, in, N]
        return kernels, p_list


# ---------------------------
# Multi-layer S4 encoder using conv1d_direct (always)
# ---------------------------
class S4Encoder(nn.Module):
    """
    Multi-layer S4 encoder that always uses convolutional path (time-domain kernels + conv1d)
    Interface consistent with previous encoder:
        encoder = S4Encoder(seq_len, config)
        embedding = encoder(obs_seq)   # obs_seq [B, T, input_dim] -> embedding [B, embed_dim]

    Config keys:
        input_dim: input feature dim per step
        embed_dim: final embedding dim
        ssm_hidden: hidden_dim H
        ssm_layers: number of stacked S4Cell layers
        s4_rank: low-rank r
        clamp_diagonal: clamp for Hippo diag
        readout_dim: per-layer readout dim (optional)
    """
    def __init__(self, seq_len, config):
        super().__init__()
        self.seq_len = int(seq_len)
        self.input_dim = int(config.get('input_dim', config.get('embed_dim', 20)))
        self.embed_dim = int(config.get('embed_dim', self.input_dim))
        self.hidden_dim = int(config.get('ssm_hidden', 64))
        self.num_layers = int(config.get('ssm_layers', 2))
        self.rank = int(config.get('s4_rank', 8))
        self.clamp_diagonal = float(config.get('clamp_diagonal', 0.98))

        # input projection to hidden_dim (so each S4Cell sees input_dim == hidden_dim)
        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)

        # build stacked S4 cells
        self.blocks = nn.ModuleList([
            S4Cell(
                input_dim=self.hidden_dim,
                hidden_dim=self.hidden_dim,
                rank=self.rank,
                readout_dim=self.hidden_dim,
                clamp_diagonal=self.clamp_diagonal
            ) for _ in range(self.num_layers)
        ])

        # per-layer normalization and output readout
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden_dim) for _ in range(self.num_layers)])
        # final readout to embed_dim
        self.readout = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.embed_dim),
            nn.GELU()
        )

    def forward(self, obs_seq):
        """
        obs_seq: [B, T, input_dim]
        returns: [B, embed_dim]

        Implementation detail:
            - For each S4Cell block we compute its kernels up to length T via compute_conv_kernel
            - We then apply conv1d with these kernels to the (projected) input sequence in a single parallel call
            - We compute s_final (last hidden state) from the last step of the conv output
        """
        assert obs_seq.dim() == 3, "Expected obs_seq [B, T, input_dim]"
        Bsz, T, D = obs_seq.shape
        device = obs_seq.device
        dtype = obs_seq.dtype
        # allow runtime seq_len different from constructor but compute kernels up to T

        # project input once
        x = self.input_proj(obs_seq)  # [B, T, H]

        s_final = None
        # iterate stacked blocks using conv1d kernel path
        for blk, norm in zip(self.blocks, self.norms):
            # compute kernels K_k = C A^k B  -> shape [readout, in, T]
            kernels, p_list = blk.compute_conv_kernel(T, device=device, dtype=dtype)
            # sanity check
            if kernels is None or kernels.dim() != 3:
                raise RuntimeError(
                    f"S4 block.compute_conv_kernel returned unexpected kernels shape: {None if kernels is None else tuple(kernels.shape)}")
            K = kernels.size(2)
            if K <= 0:
                raise RuntimeError(
                    f"S4 kernel length is zero (K={K}). Check seq length T={T} and compute_conv_kernel implementation.")

            # conv1d expects input [B, in, T]
            u = x.permute(0, 2, 1).contiguous()  # [B, in, T]
            # reverse kernel time axis in a robust way using torch.flip
            # (avoid using negative-step slicing which may fail on some platforms)
            weight = kernels.to(device=device, dtype=dtype)
            weight = torch.flip(weight, dims=[2]).contiguous()  # [out, in, K]

            # apply conv1d with padding = K-1 for causal outputs alignment
            out_full = F.conv1d(u, weight, bias=None, padding=K - 1)  # [B, out, T + K - 1]
            out = out_full[:, :, (K - 1):(K - 1 + T)]  # [B, out, T]
            y_seq = out.permute(0, 2, 1).contiguous()  # [B, T, out]

            # compute s_final (last hidden state) via p_list:
            p_stack = torch.stack(p_list, dim=0).to(device=device, dtype=dtype)  # [T, H, in]
            p_rev = p_stack.flip(dims=[0])  # [T, H, in]
            B_seq = x  # [B, T, in]
            s_final = torch.einsum('bji,jhi->bh', B_seq, p_rev)  # [B, H]
            if hasattr(blk, 'state_norm'):
                s_final = blk.state_norm(s_final)

            # compute residual-from-input skip_seq
            if blk.res_proj is None:
                skip_seq = x  # [B, T, in]
            else:
                B_, N_, D_ = x.shape
                flat = x.contiguous().view(B_ * N_, D_)
                proj_flat = blk.res_proj(flat)
                skip_seq = proj_flat.view(B_, N_, -1)  # [B, T, out]
            skip_seq = blk.res_norm(skip_seq)

            # add scaled residual (broadcast scalar)
            y_seq = y_seq + (blk.res_scale * skip_seq)

            # layer output and residual normalization
            x = norm(y_seq)

        # final readout: use last s_final -> embed_dim
        if s_final is None:
            # fallback: mean pooling
            s_final = x.mean(dim=1)
        emb = self.readout(s_final)
        return emb


