"""
Neural network layers for lite floorplanning models.

Block-token representation:
  - token state: (cx, cy, w, h)
  - order-invariant: no per-index identity embedding
"""

import math

import torch
from torch import nn, Tensor


class TimestepEmbedder(nn.Module):
    """
    Converts a continuous scalar timestep into a high-dimensional vector
    using standard sinusoidal positional embeddings followed by a flat MLP.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Precompute frequencies in __init__ to save compute during forward pass
        half_dim = hidden_dim // 2
        emb_scale = math.log(10000.0) / half_dim
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb_scale)

        # Register as a buffer so it moves to the correct device automatically
        self.register_buffer("freqs", freqs)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        # t: (batch_size,) in [0, 1] — rescaled to the usual diffusion range so
        # the sinusoidal frequencies span it the way they were designed to.
        t_scaled = t * 1000.0

        args = t_scaled.unsqueeze(1) * self.freqs.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        # Pad with zeros if hidden_dim is odd
        if self.hidden_dim % 2 == 1:
            embedding = torch.nn.functional.pad(embedding, (0, 1))

        return self.mlp(embedding)


class AdaLNZero(nn.Module):
    """
    Adaptive Layer Normalization with Zero Initialization.
    Predicts scale, shift, and a residual gating parameter (alpha).
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        # Predict shift (beta), scale (gamma), and gate (alpha)
        self.proj = nn.Linear(embed_dim, embed_dim * 3)

        # Zero-init: shift=scale=gate=0, so every block starts as the identity
        # and the residual stream is untouched until training opens the gates.
        nn.init.constant_(self.proj.weight, 0)
        nn.init.constant_(self.proj.bias, 0)

    def forward(self, x: Tensor, t_emb: Tensor) -> tuple[Tensor, Tensor]:
        shift, scale, gate = self.proj(t_emb).chunk(3, dim=-1)

        # (B, D) -> (B, 1, D): one modulation shared by every token.
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
        gate = gate.unsqueeze(1)

        modulated_x = self.norm(x) * (1 + scale) + shift
        return modulated_x, gate


class FinalAdaLN(nn.Module):
    """
    Standard Adaptive Layer Normalization for the final output layer.
    Predicts only scale and shift (no residual gate).
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.proj = nn.Linear(embed_dim, embed_dim * 2)

        # Zero-init so it starts as an identity mapping
        nn.init.constant_(self.proj.weight, 0)
        nn.init.constant_(self.proj.bias, 0)

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        shift, scale = self.proj(t_emb).chunk(2, dim=-1)

        # (B, D) -> (B, 1, D): one modulation shared by every token.
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)

        return self.norm(x) * (1 + scale) + shift


class FloorplanEmbedding(nn.Module):
    """
    Tokenizer for the block state: a linear projection of the rectangle
    (cx, cy, w, h) into the hidden dimension.

    Deliberately no per-index identity embedding: blocks carry no meaningful
    order, and everything that distinguishes them (connectivity, area budget,
    placement constraints) already reaches the model through the conditioning
    stream. Leaving it out makes the model permutation-equivariant.
    """
    def __init__(self, coord_dim: int = 4, embed_dim: int = 256):
        super().__init__()
        self.rect_proj = nn.Linear(coord_dim, embed_dim)

    def forward(self, rects: Tensor, padd_mask: Tensor = None) -> Tensor:
        embeddings = self.rect_proj(rects)

        # zero padded slots so intermediate hidden states stay clean
        # even though downstream masks already prevent any gradient leak.
        if padd_mask is not None:
            embeddings = embeddings * padd_mask.unsqueeze(-1)
        return embeddings


class FloorplanAttentionBlock(nn.Module):
    """
    One transformer block over the block tokens: two parallel self-attentions
    (``gsa`` sees every non-padded block, ``rca`` only connectivity neighbours),
    a cross-attention (``cxa``) into the encoded block features, and an FFN.
    Time conditioning enters through AdaLN-Zero on each of the three residuals.
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if ffn_dim == 0:
            ffn_dim = 4 * embed_dim

        # Self-attention over geometry: global (padding-masked) and
        # connectivity-restricted, summed into one residual.
        self.gsa = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.rca = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)

        # Cross-attention into the conditioning stream.
        self.cxa = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)

        self.adaln1 = AdaLNZero(embed_dim)
        self.adaln2 = AdaLNZero(embed_dim)
        self.adaln3 = AdaLNZero(embed_dim)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: Tensor,
        t_emb: Tensor,
        c_emb: Tensor,
        expanded_gsa_mask: Tensor,
        expanded_rca_mask: Tensor,
    ) -> Tensor:

        # 1. Self-attention (time-modulated, zero-gated residual)
        x_norm1, gate1 = self.adaln1(x, t_emb)
        gsa_out, _ = self.gsa(x_norm1, x_norm1, x_norm1, attn_mask=expanded_gsa_mask)
        rca_out, _ = self.rca(x_norm1, x_norm1, x_norm1, attn_mask=expanded_rca_mask)
        x = x + gate1 * self.dropout1(gsa_out + rca_out)

        # 2. Cross-attention into the conditioning. The gsa mask is reused
        # because it encodes exactly the padding, which is what has to be
        # blocked here too (queries and keys are the same block sequence).
        x_norm2, gate2 = self.adaln2(x, t_emb)
        cxa_out, _ = self.cxa(query=x_norm2, key=c_emb, value=c_emb, attn_mask=expanded_gsa_mask)
        x = x + gate2 * self.dropout2(cxa_out)

        # 3. Feed forward
        x_norm3, gate3 = self.adaln3(x, t_emb)
        x = x + gate3 * self.ffn(x_norm3)

        return x
