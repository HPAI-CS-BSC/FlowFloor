"""
Flow matching model for lite floorplanning.

State per block token: (cx, cy, w, h) in normalized die coordinates.
"""

import torch
from torch import nn, Tensor

from .layers import FloorplanEmbedding, FloorplanAttentionBlock, TimestepEmbedder, FinalAdaLN
from ..dataset import BLOCK_FEAT_DIM, build_null_block_features


# ODE solvers accepted by ``ode_step`` (and the ``sampling.solver`` config key).
SOLVERS = ("euler", "midpoint", "rk4")


def ode_step(evaluate, rects: Tensor, t_start: float, t_end: float,
             solver: str = "midpoint") -> Tensor:
    """One integration step of the velocity field ``evaluate(x, t)``.

      - "euler":    1 evaluation, 1st order.
      - "midpoint": 2 evaluations, 2nd order. The explicit midpoint rule
        (RK2: evaluate at t, step half-way, take the full step with the
        mid-point velocity).
      - "rk4":      4 evaluations, 4th order — often allows fewer steps for the
        same final quality.

    Shared by ``FloorplanFlowModel.step`` and ``EnsembleFlowModel.step``.
    """
    dt = t_end - t_start
    if solver == "euler":
        return rects + dt * evaluate(rects, t_start)
    if solver == "midpoint":
        v_start = evaluate(rects, t_start)
        v_mid = evaluate(rects + v_start * dt / 2, t_start + dt / 2)
        return rects + dt * v_mid
    if solver == "rk4":
        k1 = evaluate(rects,                     t_start)
        k2 = evaluate(rects + 0.5 * dt * k1,     t_start + 0.5 * dt)
        k3 = evaluate(rects + 0.5 * dt * k2,     t_start + 0.5 * dt)
        k4 = evaluate(rects +       dt * k3,     t_start +       dt)
        return rects + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")


class FloorplanFlowModel(nn.Module):
    """Velocity field of the rectangle flow.

    Given the current layout ``x_t`` (one ``(cx, cy, w, h)`` token per block),
    the flow time ``t`` and the per-block conditioning features, ``forward``
    predicts the velocity that transports ``x_t`` toward a finished floorplan.
    ``step`` integrates one ODE step of that field, optionally with
    classifier-free guidance; ``sampling.sample_floorplan_batch`` chains the steps.

    Two masks shape the output and are the mechanism behind hard constraint
    satisfaction: ``padd_mask`` zeroes padded slots, and ``grad_mask`` zeroes
    the coordinates that fixed/preplaced blocks are not allowed to change — so
    those coordinates keep whatever value the noise prior seeded them with.
    """

    # Every candidate of one sample shares this model's conditioning, so a whole
    # pool can be integrated as one batch (see sampling.sample_floorplan_batch).
    supports_batched_sampling = True

    def __init__(
        self,
        coord_dim: int = 4,
        max_blocks: int = 120,
        hidden_dim: int = 256,
        num_attention_layers: int = 3,
        num_heads: int = 8,
        num_mlp_layers: int = 2,
        ffn_dim: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.max_blocks = max_blocks
        self.num_heads = num_heads

        # Input tokenization (geometry only — features enter via cross-attention)
        self.embedding = FloorplanEmbedding(coord_dim=coord_dim, embed_dim=hidden_dim)

        # Time tokenization
        self.time_embedder = TimestepEmbedder(hidden_dim)

        # Conditioning encoder: small FFN over per-block features producing the
        # key/value sequence for cross-attention. Final LayerNorm keeps the
        # cross-attn scores well-scaled.
        self.cond_encoder = nn.Sequential(
            nn.Linear(BLOCK_FEAT_DIM, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Hand-crafted null conditioning token used by classifier-free guidance.
        # It replaces block_features for dropped samples during training and
        # for the unconditional pass during sampling.
        # Buffer -> follows .to(device)/dtype and counts as 0 parameters.
        # persistent=False -> not written to / read from state_dict, so a checkpoint
        # can't silently overwrite the hand-crafted constant.
        null = build_null_block_features()
        self.register_buffer("null_features", null.view(1, 1, BLOCK_FEAT_DIM), persistent=False)

        self.attention_blocks = nn.ModuleList(
            [
                FloorplanAttentionBlock(
                    embed_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_attention_layers)
            ]
        )

        # Final modulation before output
        self.final_norm = FinalAdaLN(hidden_dim)

        # MLP output layers
        mlp_layers = []
        for _ in range(num_mlp_layers - 1):
            mlp_layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
        mlp_layers.append(nn.Linear(hidden_dim, coord_dim))
        self.mlp = nn.Sequential(*mlp_layers)

    def _prepare_mask(self, mask: Tensor) -> Tensor:
        """Attention mask in the additive float form ``nn.MultiheadAttention``
        wants. A bool ``(B, N, N)`` mask (``True`` = blocked) is converted and
        repeated per head, giving ``(B * num_heads, N, N)``. An already-float mask
        is returned untouched, so the sampler can build it once per trajectory
        (as a 2-D ``(N, N)`` mask that broadcasts over batch and heads) instead of
        paying the conversion on every forward.

        ``-1e9`` rather than ``-inf``: a fully masked row (a padded block
        attending to nothing) would otherwise softmax to NaN and poison the
        whole batch; with a finite value it gets uniform attention and is then
        zeroed by ``padd_mask``."""
        if mask.is_floating_point():
            return mask
        return mask.float().masked_fill(mask, -1e9).repeat_interleave(self.num_heads, dim=0)

    def forward(
        self,
        rects: Tensor,
        t: Tensor,
        padd_mask: Tensor,
        att_gsa_mask: Tensor,
        att_rca_mask: Tensor,
        block_features: Tensor,
        grad_mask: Tensor,
    ) -> Tensor:
        # 1. Process Spatial Input (x_t) — geometry only
        x = self.embedding(rects, padd_mask)

        # 2. Process Time (t), a (batch_size,) tensor
        t_emb = self.time_embedder(t)

        # 3. Process Conditioning (c) — separate stream consumed by cross-attention
        c_emb = self.cond_encoder(block_features)

        final_gsa_mask = self._prepare_mask(att_gsa_mask)
        final_rca_mask = self._prepare_mask(att_rca_mask)

        # 4. Pass through Transformer Blocks
        for attn_block in self.attention_blocks:
            x = attn_block(
                x,
                t_emb=t_emb,
                c_emb=c_emb,
                expanded_gsa_mask=final_gsa_mask,
                expanded_rca_mask=final_rca_mask,
            )

        # 5. Final Output Modulated by Time
        x = self.final_norm(x, t_emb)
        v = self.mlp(x)
        v = v * padd_mask.unsqueeze(-1)
        v = v * grad_mask
        return v

    def step(
        self,
        rects: Tensor,
        t_start: float,
        t_end: float,
        padd_mask: Tensor,
        att_gsa_mask: Tensor,
        att_rca_mask: Tensor,
        block_features: Tensor,
        grad_mask: Tensor,
        solver: str = "midpoint",
        cfg_scale: float = 0.0,
        guidance_fn=None,
        guidance_scale: float = 0.0,
    ) -> Tensor:
        """
        Integrate one solver step of the velocity field from t_start to t_end
        (see ``ode_step``). cfg_scale > 0 enables classifier-free guidance: each
        evaluation is run twice (real conditioning + the hand-crafted null token)
        and combined as v = (1+w) * v_cond - w * v_uncond.

        ``guidance_fn`` is the closure built by
        ``guidance.make_floorplan_guidance_fn``; with a non-zero ``guidance_scale``
        every solver evaluation adds v = v + guidance_scale * guidance_fn(x, t, v),
        a descent direction on analytic geometry penalties. It is applied AFTER the
        CFG combination, so it corrects the velocity actually integrated.
        """
        batch_size = rects.shape[0]
        device = rects.device

        null_features = self.null_features.expand_as(block_features)
        guided = guidance_fn is not None and guidance_scale != 0.0

        def evaluate(x: Tensor, t_scalar: float) -> Tensor:
            t_tensor = torch.full((batch_size,), t_scalar, device=device)
            v = self.forward(x, t_tensor, padd_mask, att_gsa_mask, att_rca_mask, block_features, grad_mask)
            if cfg_scale > 0.0:
                v_uncond = self.forward(x, t_tensor, padd_mask, att_gsa_mask, att_rca_mask, null_features, grad_mask)
                v = (1.0 + cfg_scale) * v - cfg_scale * v_uncond
            if guided:
                v = v + guidance_scale * guidance_fn(x, t_scalar, v)
            return v

        return ode_step(evaluate, rects, t_start, t_end, solver)
