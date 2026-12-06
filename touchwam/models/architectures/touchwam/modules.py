"""Compact tactile flow stream and additive bridges for TouchWAM.

The codec is a fixed, invertible patch layout, not a learned VAE. This keeps
the flow targets stationary on small datasets and preserves sparse contacts.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


class TactilePatchCodec(nn.Module):
    def __init__(self, map_size=32, patch_size=16, distance_scale_m=0.015):
        super().__init__()
        if map_size < 8 or patch_size < 1 or map_size % patch_size or distance_scale_m <= 0:
            raise ValueError("Invalid tactile map/patch size or distance scale")
        self.map_size, self.patch_size = map_size, patch_size
        self.distance_scale_m = distance_scale_m
        self.patches_per_site = (map_size // patch_size) ** 2
        self.tokens_per_frame = 10 * self.patches_per_site
        self.patch_dim = 2 * patch_size**2

    def patchify(self, maps):
        return rearrange(
            maps,
            "b t n c (h p) (w q) -> b (t n h w) (c p q)",
            p=self.patch_size,
            q=self.patch_size,
        )

    def unpatchify(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1] % self.tokens_per_frame or tokens.shape[2] != self.patch_dim:
            raise ValueError("Invalid tactile patch tensor")
        grid = self.map_size // self.patch_size
        return rearrange(
            tokens,
            "b (t n h w) (c p q) -> b t n c (h p) (w q)",
            n=10,
            h=grid,
            w=grid,
            c=2,
            p=self.patch_size,
            q=self.patch_size,
        )

    def encode(self, maps, valid):
        if maps.ndim != 6 or maps.shape[2:] != (10, 2, self.map_size, self.map_size):
            raise ValueError("Tactile maps must be [B,T,10,2,map_size,map_size]")
        if valid.shape != maps.shape[:3] or valid.dtype != torch.bool:
            raise ValueError("Tactile validity must be bool [B,T,10]")
        valid = valid & torch.isfinite(maps).flatten(3).all(-1)
        maps = torch.where(valid[..., None, None, None], maps, 0)
        contact = maps[:, :, :, 1].clamp(0, 1)
        distance = (maps[:, :, :, 0] / self.distance_scale_m).clamp(-1, 1) * (contact > 0)
        normalized = torch.stack((distance, 2 * contact - 1), dim=3)
        normalized = normalized.masked_fill(~valid[..., None, None, None], 0)
        token_valid = valid.flatten(1).repeat_interleave(self.patches_per_site, dim=1)
        return self.patchify(normalized), token_valid

    def decode(self, tokens):
        maps = self.unpatchify(tokens)
        contact = ((maps[:, :, :, 1] + 1) / 2).clamp(0, 1)
        distance = maps[:, :, :, 0].clamp(-1, 1) * self.distance_scale_m
        # Probabilities stay continuous; geometry is only defined on contact.
        distance = distance.masked_fill(contact < 0.5, 0)
        return torch.stack((distance, contact), dim=3)


class CrossAttention(nn.Module):
    """Small attention space, independent of the base shared VA attention."""

    def __init__(self, query_dim, context_dim, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(query_dim, width)
        self.k = nn.Linear(context_dim, width)
        self.v = nn.Linear(context_dim, width)
        self.out = nn.Linear(width, query_dim)
        # Set by TactileFlowBlock: per-head (q, k) L2 caps and the shared guard statistics.
        self.qk_caps: tuple[float, float] | None = None
        self.guard_name = ""
        self.guard_stats: dict | None = None

    def forward(self, query, context, valid, *, q_weight=None, q_bias=None, k_weight=None):
        # A permanently masked-in zero slot avoids NaNs for absent sensors.
        context = context.masked_fill(~valid[..., None], 0)
        context = torch.cat((context.new_zeros(context.shape[0], 1, context.shape[-1]), context), dim=1)
        null = ~valid.any(dim=1, keepdim=True)
        safe_valid = torch.cat((null, valid), dim=1)
        q_proj = self.q(query) if (q_weight is None and q_bias is None) else F.linear(
            query, self.q.weight if q_weight is None else q_weight, self.q.bias if q_bias is None else q_bias
        )
        k_proj = self.k(context) if k_weight is None else F.linear(context, k_weight, self.k.bias)
        q, k, v = [
            rearrange(x, "b s (h d) -> b h s d", h=self.heads)
            for x in (q_proj, k_proj, self.v(context))
        ]
        if self.qk_caps is not None:
            stats = self.guard_stats if self.training else None
            q = _row_norm_cap(q, self.qk_caps[0], stats, self.guard_name + "_q")
            k = _row_norm_cap(k, self.qk_caps[1], stats, self.guard_name + "_k")
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_valid[:, None, None])
        result = self.out(rearrange(result, "b h s d -> b s (h d)"))
        return result.masked_fill(~valid.any(dim=1)[:, None, None], 0)


# Raw gate value after TactileFlowBlock.open_write_bridge; tanh(1.0) is about 0.76.
OPEN_WRITE_GATE = 1.0
# A gate trained from zero stayed below 2e-3; anything above this was opened on purpose.
LEGACY_GATE_LIMIT = 0.05

# Stateless forward caps on TactileFlowBlock's VA-read path (video_read / action_read / read_va).
# CrossAttention has no QK-norm, so prolonged high-LR fine-tuning can trigger a collinear rank-1
# explosion across LayerNorm biases, video_read, and read_va.{q,k}. Each cap sits strictly above
# the measured maximum across all healthy pretrain/fine-tune checkpoints (bit-identical when
# inactive) and well below the onset of divergence. No extra state_dict keys are added.
READ_VA_CAPS: dict[str, float] = {
    "video_read_weight": 2.8,
    "action_read_weight": 3.6,
    "read_va_q_weight": 4.0,
    "read_va_k_weight": 4.0,
    "video_read_ln_bias": 0.42,
    "video_read_bias": 0.30,
    "action_read_ln_bias": 0.50,
    "action_read_bias": 0.45,
    "read_norm_bias": 0.28,
    "read_va_q_bias": 0.80,
}


def _top_left_singular(w: torch.Tensor) -> torch.Tensor:
    """Stateless, host-sync-free estimate of the top left singular vector of fp32 ``w``."""
    with torch.no_grad():
        scale = w.abs().amax().clamp_min(1e-30)
        wn = w / scale
        g = wn @ wn.T
        for _ in range(6):  # repeated squaring: g ∝ (W W^T)^64
            g = g / g.diagonal().sum().clamp_min(1e-30)
            g = g @ g
        idx = g.diagonal().argmax().reshape(1)
        u = g.index_select(1, idx).squeeze(1)
        return u / u.norm().clamp_min(1e-30)


def _spectral_sigma(weight: torch.Tensor, gamma: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable top singular value of ``weight`` (or ``weight * diag(gamma)``) in fp32."""
    w = weight.float() if gamma is None else weight.float() * gamma.float()[None]
    u = _top_left_singular(w)
    with torch.no_grad():
        v = w.T @ u
        v = v / v.norm().clamp_min(1e-30)
    return (u @ w @ v).clamp_min(0.0)


def _spectral_cap(weight: torch.Tensor, cap: float, gamma: torch.Tensor | None = None) -> torch.Tensor:
    """Uniformly scale ``weight`` so σ1(weight * diag(gamma)) <= cap; bit-identical below cap."""
    sigma = _spectral_sigma(weight, gamma)
    cap_t = sigma.new_full((), cap)
    return weight * (cap_t / sigma.clamp_min(cap_t)).to(weight.dtype)


def _vector_norm_cap(bias: torch.Tensor, cap: float) -> torch.Tensor:
    """Scale 1-D ``bias`` so ||bias||_2 <= cap; bit-identical below cap and finite at zero."""
    norm = torch.linalg.vector_norm(bias.float())
    cap_t = norm.new_full((), cap)
    return bias * (cap_t / norm.clamp_min(cap_t)).to(bias.dtype)


# Stateless activation guards on every unbounded path of TactileFlowBlock.
#
# The VA-read weight caps above bound weights, not activations: during prolonged fine-tuning,
# unbounded self-attention q/k norms, AdaLN shift/scale, or residual streams can still grow and
# destabilize the write-back into the video/action streams.
# Each guard below rescales only the rows whose L2 norm exceeds the cap (a projection onto the
# ball): inside every cap the factor is exactly 1.0, so outputs and gradients are bit-identical
# to the unguarded block and checkpoints load and behave unchanged. Outside, the radial gradient
# is zero (no push past the cap) while the tangential gradient still flows.
# No parameters, no state_dict keys, no host synchronisation (CUDA-graph and checkpoint safe).
# Each cap sits with ample headroom (roughly 2-3x) above healthy pretraining and fine-tuning norms.
ACTIVATION_GUARD_CAPS: dict[str, float] = {
    "time": 25.0,          # time embedding (shared by all blocks), per sample
    "shift_a": 10.0,       # AdaLN chunks, per sample
    "scale_a": 15.0,
    "shift_f": 16.0,
    "scale_f": 20.0,
    "scale_a_abs": 4.0,    # element-wise |scale| (1 + scale multiplies channels)
    "scale_f_abs": 3.0,
    "history": 60.0,       # clean touch-history tokens (keys/values of self-attention and write-back)
    "future": 60.0,        # future-touch residual stream, per token
    # per-head query / key norms; |logit| <= q_cap * k_cap / sqrt(head_dim)
    "self_attn_q": 30.0, "self_attn_k": 30.0,
    "read_va_q": 25.0, "read_va_k": 130.0,
    "write_video_q": 110.0, "write_video_k": 20.0,
    "write_action_q": 30.0, "write_action_k": 25.0,
    # write-back increment relative to the stream it is added to, per token
    "video_write": 0.6, "action_write": 0.4,
}
# Spectral cap of the tactile prediction head's linear layer.
OUTPUT_HEAD_SPECTRAL_CAP = 9.0


def _row_norm_cap(x: torch.Tensor, cap: float, stats: dict | None = None, key: str | None = None) -> torch.Tensor:
    """Rescale rows (last dim) with ||row||_2 > cap onto the cap; bit-identical inside the cap."""
    norm = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True)
    cap_t = norm.new_full((), cap)
    if stats is not None and norm.numel():
        _record(stats, key, norm.amax() / cap_t)
    return x * (cap_t / norm.clamp_min(cap_t)).to(x.dtype)


def _relative_row_cap(delta: torch.Tensor, ref: torch.Tensor, ratio: float,
                      stats: dict | None = None, key: str | None = None) -> torch.Tensor:
    """Rescale rows of ``delta`` with ||delta|| > ratio * ||ref|| (``ref`` not differentiated)."""
    cap = torch.linalg.vector_norm(ref.detach().float(), dim=-1, keepdim=True).clamp_min(1e-4) * ratio
    norm = torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=True)
    if stats is not None and norm.numel():
        _record(stats, key, (norm / cap).amax())
    return delta * (cap / norm.clamp_min(cap)).to(delta.dtype)


def _abs_cap(x: torch.Tensor, cap: float, stats: dict | None = None, key: str | None = None) -> torch.Tensor:
    """Element-wise clamp to [-cap, cap]; bit-identical inside (gradient zero only for clamped elements)."""
    if stats is not None and x.numel():
        _record(stats, key, x.detach().abs().amax().float() / cap)
    return x.clamp(-cap, cap)


def _record(stats: dict, key: str, ratio: torch.Tensor) -> None:
    ratio = ratio.detach().float()
    old = stats.get(key)
    stats[key] = ratio if old is None else torch.maximum(old, ratio)


class TactileFlowBlock(nn.Module):
    """Future touch reads clean history and VA; gated touch writes back to VA.

    History is read-only. The clean visual prefix never receives a touch
    write, so noisy future touch cannot contaminate conditioning tokens.

    action_write="history": the action reads the clean touch history only. With "all" it also
    reads the future touch at that touch noise level, which training draws independently of the
    action noise level (anything from the nearly clean real future to pure noise).
    """

    def __init__(self, width, heads, video_dim, action_dim, action_write="all"):
        super().__init__()
        if action_write not in ("all", "history"):
            raise ValueError("tactile.action_write must be all or history")
        self.action_write = action_write
        self.read_caps: dict[str, float] | None = {
            **READ_VA_CAPS,
            "video_read_bias": max(READ_VA_CAPS["video_read_bias"], 1.5 * math.sqrt(width / (3.0 * video_dim))),
            "action_read_bias": max(READ_VA_CAPS["action_read_bias"], 1.5 * math.sqrt(width / (3.0 * action_dim))),
        }
        self.norm_self = nn.LayerNorm(width, elementwise_affine=False)
        self.norm_ffn = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 4 * width))
        self.self_attn = CrossAttention(width, width, width, heads)
        self.video_read = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, width))
        self.action_read = nn.Sequential(nn.LayerNorm(action_dim), nn.Linear(action_dim, width))
        self.read_norm = nn.LayerNorm(width)
        self.read_va = CrossAttention(width, width, width, heads)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.video_norm = nn.LayerNorm(video_dim)
        self.action_norm = nn.LayerNorm(action_dim)
        self.write_video = CrossAttention(video_dim, width, width, heads)
        self.write_action = CrossAttention(action_dim, width, width, heads)
        self.video_gate = nn.Parameter(torch.zeros(()))
        self.action_gate = nn.Parameter(torch.zeros(()))
        # Serving only (touchwam.serving.runtime.fold): the capped VA-read tensors computed once at
        # load time. Plain attribute, never in state_dict; ignored in train() mode.
        self._folded_read_caps: dict[str, torch.Tensor] | None = None
        # Activation guards (None disables them, for A/B checks only) and their training statistics:
        # max(norm / cap) per guard since the last read, plain attributes, never in state_dict.
        self.guard_stats: dict[str, torch.Tensor] = {}
        self.set_activation_guards(dict(ACTIVATION_GUARD_CAPS))

    def set_activation_guards(self, caps: dict[str, float] | None):
        self.guard_caps = caps
        for name in ("self_attn", "read_va", "write_video", "write_action"):
            attn = getattr(self, name)
            attn.qk_caps = None if caps is None else (caps[name + "_q"], caps[name + "_k"])
            attn.guard_name, attn.guard_stats = name, self.guard_stats

    def pop_guard_stats(self) -> dict[str, torch.Tensor]:
        """Max norm/cap ratio per guard since the last call (training forwards only); clears them."""
        out = dict(self.guard_stats)
        self.guard_stats.clear()
        return out

    def capped_read_tensors(self) -> dict[str, torch.Tensor]:
        """The capped VA-read weights/biases exactly as ``forward`` computes them each call."""
        caps = self.read_caps
        if caps is None:
            raise ValueError("read_caps is disabled; there is nothing to fold")
        out = {}
        for prefix, module in (("video_read", self.video_read), ("action_read", self.action_read)):
            ln, linear = module[0], module[1]
            out[f"{prefix}_ln_bias"] = _vector_norm_cap(ln.bias, caps[f"{prefix}_ln_bias"])
            out[f"{prefix}_weight"] = _spectral_cap(linear.weight, caps[f"{prefix}_weight"], gamma=ln.weight)
            out[f"{prefix}_bias"] = _vector_norm_cap(linear.bias, caps[f"{prefix}_bias"])
        rn = self.read_norm
        out["read_norm_bias"] = _vector_norm_cap(rn.bias, caps["read_norm_bias"])
        out["read_va_q_weight"] = _spectral_cap(self.read_va.q.weight, caps["read_va_q_weight"], gamma=rn.weight)
        out["read_va_q_bias"] = _vector_norm_cap(self.read_va.q.bias, caps["read_va_q_bias"])
        out["read_va_k_weight"] = _spectral_cap(self.read_va.k.weight, caps["read_va_k_weight"])
        return out

    def _folded_read_proj(self, prefix: str, module: nn.Sequential, x: torch.Tensor, folded: dict):
        ln = module[0]
        normed = F.layer_norm(x, ln.normalized_shape, ln.weight, folded[f"{prefix}_ln_bias"], ln.eps)
        return F.linear(normed, folded[f"{prefix}_weight"], folded[f"{prefix}_bias"])

    def _read_proj(self, module: nn.Sequential, x: torch.Tensor, *, weight_cap: float, ln_bias_cap: float, bias_cap: float):
        ln, linear = module[0], module[1]
        ln_bias = _vector_norm_cap(ln.bias, ln_bias_cap)
        normed = F.layer_norm(x, ln.normalized_shape, ln.weight, ln_bias, ln.eps)
        w = _spectral_cap(linear.weight, weight_cap, gamma=ln.weight)
        b = _vector_norm_cap(linear.bias, bias_cap)
        return F.linear(normed, w, b)

    @torch.no_grad()
    def read_cap_ratios(self) -> dict[str, float]:
        """Raw norm / cap ratios on the VA-read path (values > 1.0 indicate the cap is binding)."""
        caps = self.read_caps or READ_VA_CAPS
        v_ln, v_lin = self.video_read[0], self.video_read[1]
        a_ln, a_lin = self.action_read[0], self.action_read[1]
        return {
            "video_read_weight": float(_spectral_sigma(v_lin.weight, v_ln.weight)) / caps["video_read_weight"],
            "action_read_weight": float(_spectral_sigma(a_lin.weight, a_ln.weight)) / caps["action_read_weight"],
            "read_va_q_weight": float(_spectral_sigma(self.read_va.q.weight, self.read_norm.weight)) / caps["read_va_q_weight"],
            "read_va_k_weight": float(_spectral_sigma(self.read_va.k.weight)) / caps["read_va_k_weight"],
            "video_read_ln_bias": float(torch.linalg.vector_norm(v_ln.bias.float())) / caps["video_read_ln_bias"],
            "video_read_bias": float(torch.linalg.vector_norm(v_lin.bias.float())) / caps["video_read_bias"],
            "action_read_ln_bias": float(torch.linalg.vector_norm(a_ln.bias.float())) / caps["action_read_ln_bias"],
            "action_read_bias": float(torch.linalg.vector_norm(a_lin.bias.float())) / caps["action_read_bias"],
            "read_norm_bias": float(torch.linalg.vector_norm(self.read_norm.bias.float())) / caps["read_norm_bias"],
            "read_va_q_bias": float(torch.linalg.vector_norm(self.read_va.q.bias.float())) / caps["read_va_q_bias"],
        }

    @torch.no_grad()
    def open_write_bridge(self):
        """Move the zero of the write-back from the scalar gate to the output projection.

        With a zero gate in front of randomly initialised write branches, the
        branches receive a gradient scaled by the gate and the gate receives the
        inner product of the loss gradient with a random projection. Neither
        moves: after pretraining and fine-tuning the write weights were still at
        their initial distribution and the gates at about 1e-3. A zero output
        projection behind an open gate writes the same zero at this step, and its
        gradient is no longer scaled by the gate.
        """
        for write in (self.write_video, self.write_action):
            write.out.weight.zero_()
            write.out.bias.zero_()
        self.video_gate.fill_(OPEN_WRITE_GATE)
        self.action_gate.fill_(OPEN_WRITE_GATE)

    def forward(self, future, history, future_valid, history_valid, time, video, action, clean_video_tokens):
        g = self.guard_caps
        st = self.guard_stats if self.training else None
        if g is not None:
            time = _row_norm_cap(time, g["time"], st, "time")
            history = _row_norm_cap(history, g["history"], st, "history")
            future = _row_norm_cap(future, g["future"], st, "future")
        shift_a, scale_a, shift_f, scale_f = self.modulation(time)[:, None].chunk(4, dim=-1)
        if g is not None:
            shift_a = _row_norm_cap(shift_a, g["shift_a"], st, "shift_a")
            scale_a = _row_norm_cap(_abs_cap(scale_a, g["scale_a_abs"], st, "scale_a_abs"), g["scale_a"], st, "scale_a")
            shift_f = _row_norm_cap(shift_f, g["shift_f"], st, "shift_f")
            scale_f = _row_norm_cap(_abs_cap(scale_f, g["scale_f_abs"], st, "scale_f_abs"), g["scale_f"], st, "scale_f")
        query = self.norm_self(future) * (1 + scale_a) + shift_a
        valid = torch.cat((history_valid, future_valid), dim=1)
        future = future + self.self_attn(query, torch.cat((history, query), dim=1), valid)
        if g is not None:
            future = _row_norm_cap(future, g["future"], st, "future")
        caps = self.read_caps
        folded = self._folded_read_caps if not self.training else None
        if caps is not None and folded is not None:
            # Same tensors and op order as the branch below, without the per-step power iterations.
            va = self._folded_read_proj("video_read", self.video_read, video, folded)
            if action is not None:
                va = torch.cat((va, self._folded_read_proj("action_read", self.action_read, action, folded)), dim=1)
            va_valid = torch.ones(va.shape[:2], dtype=torch.bool, device=va.device)
            rn = self.read_norm
            read_query = F.layer_norm(future, rn.normalized_shape, rn.weight, folded["read_norm_bias"], rn.eps)
            future = future + self.read_va(
                read_query, va, va_valid, q_weight=folded["read_va_q_weight"], q_bias=folded["read_va_q_bias"],
                k_weight=folded["read_va_k_weight"])
        elif caps is None:
            va = self.video_read(video)
            if action is not None:
                va = torch.cat((va, self.action_read(action)), dim=1)
            va_valid = torch.ones(va.shape[:2], dtype=torch.bool, device=va.device)
            future = future + self.read_va(self.read_norm(future), va, va_valid)
        else:
            va = self._read_proj(
                self.video_read,
                video,
                weight_cap=caps["video_read_weight"],
                ln_bias_cap=caps["video_read_ln_bias"],
                bias_cap=caps["video_read_bias"],
            )
            if action is not None:
                va_act = self._read_proj(
                    self.action_read,
                    action,
                    weight_cap=caps["action_read_weight"],
                    ln_bias_cap=caps["action_read_ln_bias"],
                    bias_cap=caps["action_read_bias"],
                )
                va = torch.cat((va, va_act), dim=1)
            va_valid = torch.ones(va.shape[:2], dtype=torch.bool, device=va.device)
            rn = self.read_norm
            rn_bias = _vector_norm_cap(rn.bias, caps["read_norm_bias"])
            read_query = F.layer_norm(future, rn.normalized_shape, rn.weight, rn_bias, rn.eps)
            q_w = _spectral_cap(self.read_va.q.weight, caps["read_va_q_weight"], gamma=rn.weight)
            q_b = _vector_norm_cap(self.read_va.q.bias, caps["read_va_q_bias"])
            k_w = _spectral_cap(self.read_va.k.weight, caps["read_va_k_weight"])
            future = future + self.read_va(read_query, va, va_valid, q_weight=q_w, q_bias=q_b, k_weight=k_w)
        if g is not None:
            future = _row_norm_cap(future, g["future"], st, "future")
        future = future + self.ffn(self.norm_ffn(future) * (1 + scale_f) + shift_f)
        future = future.masked_fill(~future_valid[..., None], 0)
        if g is not None:
            future = _row_norm_cap(future, g["future"], st, "future")
        memory = torch.cat((history, future), dim=1)
        dv = self.write_video(self.video_norm(video), memory, valid)
        # No in-place mutation of activations: checkpoint recomputation is safe.
        writable = torch.arange(video.shape[1], device=video.device) >= clean_video_tokens
        dv = dv * writable[None, :, None]
        dv = self.video_gate.tanh() * dv
        if g is not None:
            dv = _relative_row_cap(dv, video, g["video_write"], st, "video_write")
        video = video + dv
        if action is not None:
            context, context_valid = (history, history_valid) if self.action_write == "history" else (memory, valid)
            da = self.action_gate.tanh() * self.write_action(self.action_norm(action), context, context_valid)
            if g is not None:
                da = _relative_row_cap(da, action, g["action_write"], st, "action_write")
            action = action + da
        return future, video, action


class TactileFlowStream(nn.Module):
    def __init__(self, spec, video_dim, action_dim):
        super().__init__()
        self.spec = spec
        width, heads = spec["width"], spec["heads"]
        self.codec = TactilePatchCodec(spec["map_size"], spec["patch_size"], spec["distance_scale_m"])
        self.input_projection = nn.Sequential(
            nn.Linear(self.codec.patch_dim, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.site_embedding = nn.Embedding(10, width)
        self.patch_embedding = nn.Embedding(self.codec.patches_per_site, width)
        self.frame_embedding = nn.Embedding(spec["history"] + spec["future_frames"], width)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(layer, spec["history_layers"], enable_nested_tensor=False)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            [TactileFlowBlock(width, heads, video_dim, action_dim) for _ in spec["bridge_layers"]]
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.codec.patch_dim))

    def embed(self, tokens, start_frame, num_frames):
        device = tokens.device
        p = self.codec.patches_per_site
        position = (
            self.frame_embedding(torch.arange(start_frame, start_frame + num_frames, device=device))[:, None, None]
            + self.site_embedding(torch.arange(10, device=device))[None, :, None]
            + self.patch_embedding(torch.arange(p, device=device))[None, None]
        ).reshape(1, num_frames * 10 * p, -1)
        return self.input_projection(tokens) + position

    def encode_history(self, maps, valid):
        tokens, valid = self.codec.encode(maps, valid)
        history = self.spec["history"]
        if maps.shape[1] != history:
            raise ValueError(f"Expected {history} tactile history frames")
        tokens = self.embed(tokens, 0, history)
        tokens = torch.cat((tokens.new_zeros(tokens.shape[0], 1, tokens.shape[-1]), tokens), dim=1)
        keys = torch.cat((torch.ones(valid.shape[0], 1, dtype=torch.bool, device=valid.device), valid), dim=1)
        times = torch.cat(
            (
                torch.tensor([-1], device=tokens.device),
                torch.arange(history, device=tokens.device).repeat_interleave(self.codec.tokens_per_frame),
            )
        )
        causal = times[None, :] > times[:, None]
        tokens = self.history_encoder(tokens, mask=causal, src_key_padding_mask=~keys)[:, 1:]
        return tokens.masked_fill(~valid[..., None], 0), valid

    def prepare_future(self, noisy, timestep):
        expected = self.spec["future_frames"] * self.codec.tokens_per_frame
        if noisy.ndim != 3 or noisy.shape[1:] != (expected, self.codec.patch_dim):
            raise ValueError("noisy_tactile does not match the configured future horizon/patch layout")
        width = self.spec["width"]
        frequencies = torch.exp(-math.log(10000) * torch.arange(width // 2, device=noisy.device).float() / (width // 2))
        phase = timestep.float().reshape(-1, 1) * frequencies[None]
        time = self.time_mlp(torch.cat((phase.cos(), phase.sin()), dim=-1).to(noisy.dtype))
        return self.embed(noisy, self.spec["history"], self.spec["future_frames"]), time


def tactile_flow_loss(codec, prediction, target, clean, valid, *, positive_weight=5.0, background_weight=0.1):
    """Masked velocity MSE; contact pixels are not drowned out by empty maps."""
    error = codec.unpatchify(prediction.float() - target.float()).square()
    contact = codec.unpatchify(clean.float())[:, :, :, 1] > 0
    sensor_valid = valid.reshape(valid.shape[0], -1, 10, codec.patches_per_site).all(-1)
    pixels = sensor_valid[..., None, None].expand_as(contact)
    contact_weight = pixels * torch.where(contact, positive_weight, 1.0)
    distance_weight = pixels * torch.where(contact, 1.0, background_weight)
    loss_contact = (error[:, :, :, 1] * contact_weight).sum() / contact_weight.sum().clamp_min(1)
    loss_distance = (error[:, :, :, 0] * distance_weight).sum() / distance_weight.sum().clamp_min(1)
    return loss_contact + loss_distance, loss_contact, loss_distance
