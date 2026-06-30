# Copyright 2025 (educational / trainable BDH port)
"""
Baby Dragon Hatchling (BDH) – trainable PyTorch implementation.

Faithful to the design of Kosowski et al., "The Dragon Hatchling: The Missing
Link between the Transformer and Models of the Brain" (arXiv:2509.26507) and
the official reference repository https://github.com/pathwaycom/bdh.

Key features
------------
* Byte-level vocabulary (256 symbols). No tokenizer.
* Recurrent / universal weight sharing: the same encoder, encoder_v and decoder
  are reused at every layer pass.
* Symmetric Q=K attention with causal diagonal=-1 mask and no softmax.
* Sparse, strictly positive activations via ReLU + optional top-k hard filter.
* Fast-weight synaptic memory matrix σ updated by a Hebbian rule.
  σ replaces the traditional vector-based KV-cache during inference: the model
  carries a compact (D, N) matrix forward instead of caching every past key and
  value vector.
"""

from __future__ import annotations

import dataclasses
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class BDHConfig:
    vocab_size: int = 256                       # raw bytes
    n_embd: int = 256                           # embedding dimension D
    n_head: int = 4                             # attention heads nh
    n_layer: int = 6                            # recurrent depth
    mlp_internal_dim_multiplier: int = 128      # sets per-head width N
    dropout: float = 0.1
    target_sparsity: float = 0.05               # top-k density after ReLU
    hebbian_lr: float = 1.0                     # η in Δσ = η * outer(v, k)
    use_rope: bool = True
    gradient_checkpointing: bool = False        # recompute layer fwd during bwd

    @property
    def D(self) -> int:
        return self.n_embd

    @property
    def nh(self) -> int:
        return self.n_head

    @property
    def N(self) -> int:
        return self.mlp_internal_dim_multiplier * self.D // self.nh


# ---------------------------------------------------------------------------
# RoPE helpers (normalized-frequency variant, as in the reference repo)
# ---------------------------------------------------------------------------

def get_freqs(n: int, theta: float, dtype: torch.dtype) -> torch.Tensor:
    def quantize(t: torch.Tensor, q: int = 2) -> torch.Tensor:
        return (t / q).floor() * q

    return (
        1.0
        / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
        / (2 * math.pi)
    )


def phases_cos_sin(phases: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    phases = (phases % 1) * (2 * math.pi)
    return torch.cos(phases), torch.sin(phases)


def rope(phases: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    phases_cos, phases_sin = phases_cos_sin(phases)
    return (v * phases_cos).to(v.dtype) + (v_rot * phases_sin).to(v.dtype)


# ---------------------------------------------------------------------------
# Sparse positive firing block
# ---------------------------------------------------------------------------

class ReLULowRankFilter(nn.Module):
    """ReLU then hard top-k: strictly positive, strictly sparse firing."""

    def __init__(self, target_sparsity: float = 0.05):
        super().__init__()
        self.target_sparsity = target_sparsity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(x)
        if self.training and self.target_sparsity < 1.0:
            shape = x.shape
            flat = x.view(-1, shape[-1])
            k = max(1, int(self.target_sparsity * flat.size(-1)))
            top_vals, top_idx = torch.topk(flat, k, dim=-1, sorted=False)
            mask = torch.zeros_like(flat).scatter_(-1, top_idx, 1.0)
            x = x * mask.view(shape)
        return x


# ---------------------------------------------------------------------------
# Attention core
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """
    BDH attention.

    * Q and K are the same tensor (symmetric constraint).
    * RoPE supplies position information.
    * Causal mask with diagonal=-1: a token never attends to itself.
    * No softmax: scores are used directly as in linear attention.
    """

    def __init__(self, config: BDHConfig):
        super().__init__()
        self.config = config
        self.N = config.N
        freqs = get_freqs(self.N, theta=2**16, dtype=torch.float32)
        self.register_buffer("freqs", freqs.view(1, 1, 1, self.N))

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert K is Q
        _, _, T, _ = Q.size()

        positions = (
            torch.arange(start_pos, start_pos + T, device=Q.device, dtype=self.freqs.dtype)
            .view(1, 1, -1, 1)
        )
        r_phases = positions * self.freqs
        QR = rope(r_phases, Q)
        KR = QR

        scores = (QR @ KR.mT).tril(diagonal=-1)
        return scores @ V, KR


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class BDH(nn.Module):
    """
    Trainable BDH language model.

    Two forward paths are provided:

    1. Batched training path (state=None).
       Uses the efficient batched causal attention from the reference repo.
       Returns the final synaptic state σ_T for each layer so generation can
       continue from it without a KV-cache.

    2. Stateful inference path (state provided).
       Processes one token (or a short chunk) at a time while carrying the
       Hebbian fast-weight matrix σ forward. This is the path used by
       ``generate`` and is mathematically equivalent to the batched path.
    """

    def __init__(self, config: BDHConfig):
        super().__init__()
        self.config = config
        nh, D, N = config.nh, config.D, config.N

        self.embed = nn.Embedding(config.vocab_size, D)
        self.lm_head = nn.Parameter(torch.zeros((D, config.vocab_size)).normal_(std=0.02))

        # Shared projections, reused at every layer.
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))

        self.sparse_filter = ReLULowRankFilter(target_sparsity=config.target_sparsity)
        self.attn = Attention(config)

        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.drop = nn.Dropout(config.dropout)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        state: Optional[Tuple[int, List[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, List[torch.Tensor]]]:
        if state is None:
            return self._forward_batched(idx, targets)
        return self._forward_stateful(idx, targets, state)

    def _layer_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """One recurrent layer. Returns updated embedding and final σ_T."""
        C = self.config
        nh, N, D = C.nh, C.N, C.D
        B, _, T, _ = x.size()

        x_latent = x @ self.encoder                  # (B, nh, T, N)
        x_sparse = self.sparse_filter(x_latent)

        yKV, K_rot = self.attn(x_sparse, x_sparse, x)  # (B, nh, T, D), (B, nh, T, N)
        yKV = self.ln(yKV)

        # Final synaptic state for this layer: σ_T = η Σ_t outer(v_t, k_t).
        V = x.expand(-1, nh, -1, -1)                   # (B, nh, T, D)
        sigma_T = C.hebbian_lr * torch.einsum("bijd,bijk->bidk", V, K_rot)

        y_latent = yKV @ self.encoder_v              # (B, nh, T, N)
        y_sparse = self.sparse_filter(y_latent)
        xy_sparse = x_sparse * y_sparse
        xy_sparse = self.drop(xy_sparse)

        xy_flat = xy_sparse.transpose(1, 2).reshape(B, 1, T, nh * N)
        yMLP = xy_flat @ self.decoder                # (B, 1, T, D)
        y = self.ln(yMLP)
        x = self.ln(x + y)
        return x, sigma_T

    def _forward_batched(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, List[torch.Tensor]]]:
        B, T = idx.size()
        C = self.config
        D = C.D

        x = self.embed(idx).unsqueeze(1)  # (B, 1, T, D)
        x = self.ln(x)

        sigmas: List[torch.Tensor] = []

        for _ in range(C.n_layer):
            if C.gradient_checkpointing and self.training:
                x, sigma_T = torch.utils.checkpoint.checkpoint(
                    self._layer_forward, x, use_reentrant=False
                )
            else:
                x, sigma_T = self._layer_forward(x)
            sigmas.append(sigma_T)

        logits = x.view(B, T, D) @ self.lm_head

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )

        return logits, loss, (T, sigmas)

    def _forward_stateful(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        state: Tuple[int, List[torch.Tensor]] = (0, []),
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[int, List[torch.Tensor]]]:
        """Process ``idx`` starting from a previously computed synaptic state."""
        B, T = idx.size()
        assert B == 1, "stateful path currently supports batch size 1"

        C = self.config
        nh, N, D = C.nh, C.N, C.D
        start_pos, sigmas_in = state

        x = self.embed(idx).unsqueeze(1)  # (B, 1, T, D)
        x = self.ln(x)

        sigmas_out: List[torch.Tensor] = []

        for level in range(C.n_layer):
            sigma = (
                sigmas_in[level]
                if level < len(sigmas_in)
                else torch.zeros(B, nh, D, N, device=idx.device, dtype=x.dtype)
            )

            x_latent = x @ self.encoder                  # (B, nh, T, N)
            x_sparse = self.sparse_filter(x_latent)

            # Apply RoPE per token with absolute positions.
            positions = (
                torch.arange(
                    start_pos, start_pos + T, device=idx.device, dtype=self.attn.freqs.dtype
                )
                .view(1, 1, -1, 1)
            )
            r_phases = positions * self.attn.freqs
            x_sparse_rot = rope(r_phases, x_sparse)

            outputs: List[torch.Tensor] = []
            V = x.expand(-1, nh, -1, -1)
            for t in range(T):
                q_t = x_sparse_rot[:, :, t, :]           # (B, nh, N)
                k_t = q_t                                # symmetric Q=K
                v_t = V[:, :, t, :]                      # (B, nh, D)

                # Read from working memory.
                y_t = torch.einsum("bhdn,bhn->bhd", sigma, q_t)
                outputs.append(y_t)

                # Hebbian write: neurons that fire together wire together.
                sigma = sigma + C.hebbian_lr * torch.einsum("bhd,bhn->bhdn", v_t, k_t)

            yKV = torch.stack(outputs, dim=2)            # (B, nh, T, D)
            yKV = self.ln(yKV)

            sigmas_out.append(sigma)

            y_latent = yKV @ self.encoder_v              # (B, nh, T, N)
            y_sparse = self.sparse_filter(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = self.drop(xy_sparse)

            xy_flat = xy_sparse.transpose(1, 2).reshape(B, 1, T, nh * N)
            yMLP = xy_flat @ self.decoder
            y = self.ln(yMLP)
            x = self.ln(x + y)

        logits = x.view(B, T, D) @ self.lm_head

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )

        return logits, loss, (start_pos + T, sigmas_out)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive byte generation using persistent synaptic memory."""
        # Warm up on the prompt.
        logits, _, state = self(idx)

        for _ in range(max_new_tokens):
            logits_last = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits_last, min(top_k, logits_last.size(-1)))
                logits_last[logits_last < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits_last, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Feed only the new byte; σ is carried forward.
            idx = torch.cat((idx, idx_next), dim=1)
            logits, _, state = self(idx_next, state=state)

        return idx

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
