"""3PHUPFFM backbone: GridSFM's block recipe on a phase-terminal graph.

Each block = per-graph linear global attention (reused from GridSFM) + edge-conditioned
message passing over the admittance graph + per-node MLP, all pre-LN residual. Heads:
the correction delta to two Aitken-extrapolated CCI iterations (local phasor frame, per-scenario scale), a
per-graph convergence logit (GridSFM's feasibility head; here: does the volt-var-controlled
AC power flow solve), and the state the discrete controls settle in: a logit per switched
capacitor bank (closed) and a signed tap move per regulator unit. Like the voltages, both
are a prior plus a learned correction: the prior is what the exact control rules ask for
on the base voltage (`Feeder.rule_on`), which is where zero-initialised heads start.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .data import EDGE_DIM, NODE_DIM, SIGNAL_DIM

TAP_REACH = 1       # the tap head moves the linearised loop's result by at most this many steps
RULE_LOGIT = 3.0    # confidence (logit) in the state where the linearised control loop rests


@dataclass
class ModelConfig:
    hidden: int = 128
    edge_hidden: int = 32
    blocks: int = 8
    hops_per_block: int = 2
    heads: int = 4
    checkpointing: bool = True   # recompute blocks in backward; activations dominate memory
    conv_signal: int = SIGNAL_DIM   # contraction inputs of the convergence head; 0 in weights up to v0.3


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class EdgeConv(nn.Module):
    """m_ij = MLP(h_i, h_j, e_ij); mean-aggregate into i; mix with the root."""

    def __init__(self, d, de):
        super().__init__()
        self.msg = _mlp(2 * d + de, d, d)
        self.out = nn.Linear(2 * d, d)

    def forward(self, h, src, dst, e, inv_deg):
        m = self.msg(torch.cat([h[dst], h[src], e], -1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg
        return self.out(torch.cat([h, agg], -1))


class PaddedLinearSelfAttention(nn.Module):
    """Per-graph linear self-attention on a padded layout."""

    def __init__(self, hidden_dim, num_heads=4):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("The hidden dimension must be divisible by the attention head count")
        self.num_heads = num_heads
        self.d_k = hidden_dim // num_heads
        self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.normal_(self.W_o.weight, mean=0.0, std=0.02)

    def forward(self, h, g):
        N, H, Dk, G = h.size(0), self.num_heads, self.d_k, g["n_graphs"]
        batch, pos, nmax = g["batch"], g["pos"], g["nmax"]

        def pad(x):
            out = x.new_zeros(G, nmax, H, Dk)
            out[batch, pos] = x
            return out

        Qp = pad(nn.functional.elu(self.W_q(h).view(N, H, Dk)) + 1.0)
        Kp = pad(nn.functional.elu(self.W_k(h).view(N, H, Dk)) + 1.0)
        V = pad(self.W_v(h).view(N, H, Dk))
        KV = torch.einsum("gnhk,gnhv->ghkv", Kp, V)
        num = torch.einsum("gnhk,ghkv->gnhv", Qp, KV)[batch, pos]
        den = torch.einsum("gnhk,ghk->gnh", Qp, Kp.sum(1))[batch, pos].clamp_min(1e-6)
        return self.W_o((num / den.unsqueeze(-1)).reshape(N, H * Dk))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.hidden
        self.hops = cfg.hops_per_block
        self.ln_attn, self.attn = nn.LayerNorm(d), PaddedLinearSelfAttention(d, cfg.heads)
        self.ln_conv = nn.ModuleList(nn.LayerNorm(d) for _ in range(self.hops))
        self.conv = EdgeConv(d, cfg.edge_hidden)   # weight-shared across hops
        self.ln_ffn, self.ffn = nn.LayerNorm(d), _mlp(d, 4 * d, d)

    def forward(self, h, g):
        h = h + self.attn(self.ln_attn(h), g)
        for ln in self.ln_conv:
            h = h + self.conv(ln(h), g["src"], g["dst"], g["e"], g["inv_deg"])
        return h + self.ffn(self.ln_ffn(h))


def graph_pool(h, b):
    """Per-graph mean and max of node embeddings."""
    G, n = b["n_graphs"], h.size(0)
    cnt = torch.zeros(G, device=h.device).index_add_(0, b["batch"], torch.ones(n, device=h.device))
    mean = torch.zeros(G, h.size(1), device=h.device).index_add_(0, b["batch"], h) / cnt.clamp_min(1)[:, None]
    mx = torch.full((G, h.size(1)), -1e4, device=h.device).scatter_reduce(
        0, b["batch"][:, None].expand_as(h), h, reduce="amax")
    return mean, mx


class ThreePhaseUPFFM(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        # Input standardisation, fit on training feeders only (see train.fit_feature_norm).
        self.register_buffer("x_mean", torch.zeros(NODE_DIM))
        self.register_buffer("x_std", torch.ones(NODE_DIM))
        self.register_buffer("e_mean", torch.zeros(EDGE_DIM))
        self.register_buffer("e_std", torch.ones(EDGE_DIM))
        self.node_in = _mlp(NODE_DIM, d, d)
        self.edge_in = _mlp(EDGE_DIM, cfg.edge_hidden, cfg.edge_hidden)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.blocks))
        self.ln_out = nn.LayerNorm(d)
        self.volt_head = _mlp(d, d, 2)
        self.conv_head = _mlp(2 * d + cfg.conv_signal, d, 1)
        self.cap_head = _mlp(d, d, 1)               # per switched bank: settles closed
        self.tap_head = _mlp(d, d, 2 * TAP_REACH + 1)   # per regulator unit: steps off the loop's tap position
        # Start exactly at the base (cci2 + Aitken) and at the control rules applied to it.
        for head in (self.volt_head, self.cap_head, self.tap_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, b):
        h = self.encode(b)
        delta = self.volt_head(h) * b["free"].unsqueeze(-1).to(h.dtype)
        # e = scale * u * delta  (complex multiply in re/im)
        s = b["scale"]
        e_re = s * (b["u_re"] * delta[:, 0] - b["u_im"] * delta[:, 1])
        e_im = s * (b["u_re"] * delta[:, 1] + b["u_im"] * delta[:, 0])
        mean, mx = graph_pool(h, b)
        inputs = [mean, mx] + ([b["signal"][:, :self.cfg.conv_signal]] if self.cfg.conv_signal else [])
        logit = self.conv_head(torch.cat(inputs, -1)).squeeze(-1)
        return {"delta": delta, "e_re": e_re, "e_im": e_im, "conv_logit": logit, **self.control(h, b)}

    def control(self, h, b):
        """Bank logits (mean embedding of the bank's measured terminals) and tap logits (the
        unit's tap-side terminal; a gang shares the mean over its units) as corrections to
        the state where the control loop rests on the linear network (`Feeder.rule_settle`
        on the base voltage): closed/open per bank, and -1 / 0 / +1 step per unit."""
        ok = b["cap_ok"].to(h.dtype).unsqueeze(-1)
        bank = (h[b["cap_node"]] * ok).sum(1) / ok.sum(1).clamp_min(1)
        unit, owner = h[b["reg_node"]], b["reg_owner"]
        total = torch.zeros(b["reg_groups"], h.size(1), dtype=h.dtype, device=h.device).index_add_(0, owner, unit)
        count = torch.zeros(b["reg_groups"], dtype=h.dtype, device=h.device).index_add_(0, owner, torch.ones_like(unit[:, 0]))
        shared = (total / count.clamp_min(1).unsqueeze(-1))[owner]
        unit = torch.where(b["reg_gang"].unsqueeze(-1), shared, unit)
        prior = torch.where(b["cap_prior"], RULE_LOGIT, -RULE_LOGIT).to(h.dtype)
        centre = F.one_hot(torch.tensor(TAP_REACH, device=h.device), 2 * TAP_REACH + 1).to(h.dtype) * RULE_LOGIT
        logits = self.tap_head(unit) + centre
        return {"cap_logit": prior + self.cap_head(bank).squeeze(-1), "tap_logits": logits,
                "tap_move": b["reg_prior"] + (logits.argmax(-1) - TAP_REACH).to(h.dtype)}

    def encode(self, b):
        """Terminal embeddings shared by the prediction heads."""
        x = (b["x"] - self.x_mean) / self.x_std
        e = (b["edge_attr"] - self.e_mean) / self.e_std
        n = x.size(0)
        deg = torch.zeros(n, device=x.device).index_add_(0, b["dst"], torch.ones_like(b["dst"], dtype=x.dtype))
        g = {"batch": b["batch"], "n_graphs": b["n_graphs"], "src": b["src"], "dst": b["dst"],
             "e": self.edge_in(e), "inv_deg": (1 / deg.clamp_min(1)).unsqueeze(-1)}
        counts = torch.bincount(b["batch"], minlength=b["n_graphs"])
        g["pos"] = torch.arange(n, device=x.device) - (torch.cumsum(counts, 0) - counts)[b["batch"]]
        g["nmax"] = -(-int(counts.max()) // 256) * 256    # quantised: one MPS kernel graph per shape
        h = self.node_in(x)
        if "h_extra" in b:      # optional task-specific node embeddings
            h = h + b["h_extra"]
        for blk in self.blocks:
            h = checkpoint(blk, h, g, use_reentrant=False) if self.training and self.cfg.checkpointing else blk(h, g)
        return self.ln_out(h)

    def save(self, path, **extra):
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cpu", conv_signal=None):
        """(model, checkpoint). Weights from before the contraction inputs load without them;
        `conv_signal` widens the convergence head to that many (zero weight: same outputs)."""
        ck = torch.load(path, map_location=device, weights_only=True)  # tensors + plain dicts only
        config = {"conv_signal": 0, **ck["config"]}
        weights, extra = dict(ck["state_dict"]), max((conv_signal or 0) - config["conv_signal"], 0)
        if extra:
            old_weight = weights["conv_head.0.weight"]
            weights["conv_head.0.weight"] = torch.cat([old_weight, old_weight.new_zeros(len(old_weight), extra)], 1)
            config["conv_signal"] += extra
        model = cls(ModelConfig(**config)).to(device)
        fresh = model.state_dict()
        old = weights["x_mean"].numel()
        if old < NODE_DIM:       # weights from before the control features: those inputs get zero weight
            for key in ("node_in.0.weight", "x_mean", "x_std"):
                fresh[key][..., :old] = weights[key]
                fresh[key][..., old:] = 1.0 if key == "x_std" else 0.0
                weights[key] = fresh[key]
        for key in fresh:        # ... and the control heads keep their zero start
            if key.startswith(("cap_head", "tap_head")):
                weights.setdefault(key, torch.zeros_like(fresh[key]) if key.split(".")[1] == "2" else fresh[key])
        model.load_state_dict(weights)
        return model, ck
