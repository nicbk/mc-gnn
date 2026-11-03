"""The behavioural-cloning policy (research/training/behavioural-cloning-recipe.md).

Shape of the computation, per decision step (5 Hz):

1. **Project** the step's cached encoder tokens (576: an 18×32 grid of 16 px
   patches) from 1024 to ``d_model``.
2. **Route**: a small module mixes those tokens with a task token and returns one
   ``d_model`` vector for the step. With ``PolicyConfig.fusion`` set, the
   router's outputs then feed a per-step graph of grounded targets
   (``mcgnn.fusion``) whose action node gives the step vector instead.
   Everything else stays fixed across compared models.
3. **Temporal**: a causal transformer over the sequence of step vectors.
4. **Heads**: each step predicts its next 4 ticks (20 Hz) of VPT actions.
   Buttons: 4 learned tick queries feed a shared 8,641-way classifier (which
   also decides whether the camera moves). Camera and menu cursor (one mouse
   action, ``mcgnn.camera``), by ``PolicyConfig.camera_head``:
   - ``joint``: the same tick queries feed a 121-way classifier (VPT);
   - ``factorised``: they feed separate 11-way pitch and yaw classifiers;
   - ``flow``: a flow-matching head generates the step's 4 ticks of
     (pitch, yaw) jointly, as continuous mu-law-scaled degrees, conditioned on
     the step vector (``FlowCameraHead``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from mcgnn.actions import N_BUTTON_CLASSES, N_CAMERA_CLASSES
from mcgnn.camera import CAMERA_HEADS, N_BINS
from mcgnn.features.encoders import TOKENS_PER_STEP
from mcgnn.fusion import FUSIONS, GraphFusion, Targets
from mcgnn.qwen_fusion import NO_ROUTER_ARMS, QWEN_ARMS, QwenGraph, build_fusion


@dataclass(frozen=True)
class PolicyConfig:
    """Size of the policy. The defaults give about 25M parameters."""

    n_tasks: int  # task vocabulary size, including index 0 = "no task"
    tokens_per_step: int = TOKENS_PER_STEP  # spatial tokens per step (18x32 grid)
    feature_dim: int = 1024
    d_model: int = 512
    router_layers: int = 2
    temporal_layers: int = 4
    heads: int = 8
    ticks_per_step: int = 4
    max_steps: int = 32
    dropout: float = 0.1
    camera_head: str = "joint"  # one of mcgnn.camera.CAMERA_HEADS
    # How grounded targets enter (mcgnn.fusion.FUSIONS); "none" = no graph module,
    # the original architecture, so checkpoints saved without this field load. E5's arms
    # read Qwen's graph instead (mcgnn.qwen_fusion.QWEN_ARMS); they take no task token
    # (n_tasks = 1: index 0 only, "no task").
    fusion: str = "none"
    max_targets: int = 3
    graph_layers: int = 2
    # E5's structure tests (mcgnn.graphs.views.GRAPH_VIEWS): which part of Qwen's graph the
    # arm reads; "full" for arms A-C and for every checkpoint saved before the field.
    graph_view: str = "full"
    # The proposal's runs (user, 2026-11-03): the base transformer's first token is DINOv3's
    # CLS token, projected as the patches are, plus a learned position, instead of the
    # learned task token; ``features`` then carry the CLS as token 0 of every step
    # (stages.cls_extract, features.cls). False for every checkpoint saved before the field.
    cls_token: bool = False
    # E4-min: a text instruction node in the graph (mcgnn.instructions); needs a fusion arm.
    instructions: bool = False
    # E4-min, second policy: the instruction's vector also goes straight to the action
    # heads (added after the temporal stack), so the history cannot drown it out. The
    # first policy, with the graph path only, steered too weakly (G2, 2026-10-12).
    instruction_skip: bool = False
    # T3: phrases in the table (6 = camera only, as T2; 8 adds "Attack."/"Walk forward.") and
    # instruction slots per step (1 = camera; 2 = camera and action).
    instruction_vocab: int = 6
    instruction_slots: int = 1


def _encoder_stack(cfg: PolicyConfig, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=cfg.d_model,
        nhead=cfg.heads,
        dim_feedforward=4 * cfg.d_model,
        dropout=cfg.dropout,
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


class TransformerRouter(nn.Module):
    """Baseline router: self-attention over [task token, spatial tokens].

    Input and output ``(N, 1 + tokens_per_step, d_model)``, task token first.
    The task position's output is the step's summary; the graph arms also
    read the spatial positions.
    """

    def __init__(self, cfg: PolicyConfig):
        """Build the router's transformer layers."""
        super().__init__()
        self.layers = _encoder_stack(cfg, cfg.router_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mix the tokens; every position's output."""
        return self.layers(tokens)


class FlowCameraHead(nn.Module):
    """Flow-matching head for one step's camera chunk: ``ticks`` × (pitch, yaw).

    Rectified flow (linear path from Gaussian noise ``x0`` to the action
    ``x1``): the network predicts the velocity ``x1 - x0`` at a random time
    ``t`` and point ``(1 - t) x0 + t x1``. Sampling integrates that velocity
    from noise with Euler steps. Actions are in ``mcgnn.camera``'s mu-law
    space, [-1, 1] per value.
    """

    def __init__(self, d_model: int, ticks: int, hidden: int = 512, time_dim: int = 64):
        """Build the velocity network: an MLP over [x_t, time features, step vector]."""
        super().__init__()
        self.ticks = ticks
        self.dim = 2 * ticks
        self.register_buffer(
            "freqs", torch.exp(torch.linspace(0.0, math.log(1000.0), time_dim // 2))
        )
        self.net = nn.Sequential(
            nn.Linear(self.dim + time_dim + d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.dim),
        )

    def velocity(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``x`` ``(N, 2*ticks)``, ``t`` ``(N,)`` in [0, 1], ``cond`` ``(N, d)`` → velocity."""
        angles = t[:, None] * self.freqs[None]
        time = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.net(torch.cat([x, time.to(x.dtype), cond.to(x.dtype)], dim=-1))

    def loss(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Flow-matching loss, averaged over the ticks where the camera moved.

        Args:
            cond: ``(N, d)`` step vectors.
            target: ``(N, ticks, 2)`` actions in mu-law space.
            mask: ``(N, ticks)`` bool, True where the camera moved.
            generator: for the noise and times; validation passes a fixed one,
                so its loss does not vary between evaluations.
        """
        x1 = target.reshape(len(target), self.dim).float()
        x0 = torch.randn(x1.shape, device=x1.device, generator=generator)
        t = torch.rand(len(x1), device=x1.device, generator=generator)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        err = (self.velocity(xt, t, cond.float()) - (x1 - x0)) ** 2
        weights = mask[:, :, None].expand(-1, -1, 2).reshape(len(x1), self.dim).float()
        return (err * weights).sum() / weights.sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        steps: int = 10,
    ) -> torch.Tensor:
        """``(N, d)`` step vectors → ``(N, ticks, 2)`` actions in mu-law space.

        ``temperature`` scales the initial noise: 0 gives the deterministic
        flow from the origin, 1 samples the learned distribution.
        """
        cond = cond.float()
        noise = torch.randn(
            len(cond), self.dim, device=cond.device, generator=generator, dtype=torch.float32
        )
        x = noise * temperature
        for i in range(steps):
            t = torch.full((len(cond),), i / steps, device=cond.device)
            x = x + self.velocity(x, t, cond) / steps
        return x.clamp(-1.0, 1.0).reshape(len(cond), self.ticks, 2)


class Policy(nn.Module):
    """Frozen-feature behavioural-cloning policy with a swappable router."""

    def __init__(self, cfg: PolicyConfig, router: nn.Module | None = None):
        """Build the policy; ``router`` defaults to the transformer baseline."""
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.project = nn.Linear(cfg.feature_dim, d)
        self.spatial_pos = nn.Parameter(torch.zeros(1, cfg.tokens_per_step, d))
        if cfg.cls_token:
            if cfg.fusion not in QWEN_ARMS:
                raise ValueError("the CLS token replaces the task token: Qwen's arms only")
            self.cls_pos = nn.Parameter(torch.zeros(1, 1, d))  # marks the CLS position
        else:
            self.task_embed = nn.Embedding(cfg.n_tasks, d)
        # Experiment 6 has no base transformer (qwen_fusion.NO_ROUTER_ARMS): its graph reads the
        # projected patches and CLS directly, and takes over the base transformer's parameters.
        self.router: nn.Module | None = None
        router_parameters = 0
        if cfg.fusion in NO_ROUTER_ARMS:
            if router is not None or not cfg.cls_token:
                raise ValueError(f"{cfg.fusion!r} has no router and reads the CLS token")
            # Counted on the CPU (6.3M at the trained size): a module built inside
            # ``torch.device("meta")`` broke on the images' torch 2.8 (fabrics._import_fabrics).
            router_parameters = sum(p.numel() for p in TransformerRouter(cfg).parameters())
        else:
            self.router = router if router is not None else TransformerRouter(cfg)
        self.temporal_pos = nn.Parameter(torch.zeros(1, cfg.max_steps, d))
        self.temporal = _encoder_stack(cfg, cfg.temporal_layers)
        self.tick_queries = nn.Parameter(torch.zeros(1, 1, cfg.ticks_per_step, d))
        self.head_norm = nn.LayerNorm(d)
        self.button_head = nn.Linear(d, N_BUTTON_CLASSES)
        if cfg.camera_head not in CAMERA_HEADS:
            raise ValueError(f"camera_head must be one of {CAMERA_HEADS}, got {cfg.camera_head!r}")
        # The joint head keeps its original parameter names, so earlier checkpoints load.
        self.camera_head: nn.Module
        if cfg.camera_head == "joint":
            self.camera_head = nn.Linear(d, N_CAMERA_CLASSES)
        elif cfg.camera_head == "factorised":
            self.camera_head = nn.Linear(d, 2 * N_BINS)
        else:
            self.camera_head = FlowCameraHead(d, cfg.ticks_per_step)
        for p in (self.spatial_pos, self.temporal_pos, self.tick_queries):
            nn.init.normal_(p, std=0.02)
        if cfg.fusion not in FUSIONS + QWEN_ARMS:
            raise ValueError(f"fusion must be one of {FUSIONS + QWEN_ARMS}, got {cfg.fusion!r}")
        self.fusion: GraphFusion | None = None
        self.qwen: nn.Module | None = None  # E5's and the proposal's arms (build_fusion)
        if cfg.fusion in QWEN_ARMS:
            if cfg.instructions:
                raise ValueError("E5's arms read Qwen's graph, not E4's instructions")
            self.qwen = build_fusion(
                d, cfg.heads, cfg.graph_layers, cfg.fusion, cfg.dropout, router_parameters
            )
        elif cfg.fusion != "none":
            self.fusion = GraphFusion(
                d, cfg.heads, cfg.graph_layers, cfg.max_targets, cfg.fusion, cfg.instructions,
                cfg.instruction_vocab, cfg.instruction_slots,
            )  # fmt: skip
        elif cfg.instructions:
            raise ValueError("instructions need a graph fusion arm")
        if cfg.instruction_skip and not cfg.instructions:
            raise ValueError("instruction_skip needs instructions")
        self.instr_skip = nn.Linear(d, d) if cfg.instruction_skip else None

    def forward(
        self,
        features: torch.Tensor,
        task_ids: torch.Tensor,
        targets: Targets | None = None,
        generator: torch.Generator | None = None,
        instruction: torch.Tensor | None = None,
        graph: QwenGraph | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict action logits.

        Args:
            features: ``(B, S, tokens_per_step, feature_dim)`` encoder tokens; with
                ``cfg.cls_token``, ``(B, S, 1 + tokens_per_step, feature_dim)``, the
                CLS first.
            task_ids: ``(B,)`` int64 task indices (0 = no task).
            targets: per-step grounded targets (``mcgnn.fusion.Targets``);
                required when ``cfg.fusion`` is not ``"none"``.
            generator: the random patch sets of the ``graph_random`` arm.
            instruction: ``(B, S)`` int64 phrase indices (``mcgnn.instructions``,
                0 = none); required when ``cfg.instructions``.
            graph: E5's arms: the ``B × S`` steps' Qwen graphs, in (window,
                step) order (``mcgnn.qwen_fusion.to_device``).

        Returns:
            ``(button_logits, camera_out)``. Button logits are ``(B, S, ticks, 8641)``.
            ``camera_out`` depends on the camera head: ``joint``, logits
            ``(B, S, ticks, 121)``; ``factorised``, ``(B, S, ticks, 22)`` (11
            pitch logits, then 11 yaw logits); ``flow``, the conditioning
            ``(B, S, d)`` for ``FlowCameraHead.loss`` and ``.sample``.
        """
        if self.cfg.cls_token:
            # Token 0 of every step is DINOv3's CLS (stages.cls_extract); the rest the patches.
            cls_features, features = features[:, :, 0], features[:, :, 1:]
        b, s, n_tok, _ = features.shape
        if s > self.cfg.max_steps:
            raise ValueError(f"sequence of {s} steps exceeds max_steps={self.cfg.max_steps}")
        tokens = self.project(features) + self.spatial_pos  # (B, S, 576, d)
        if self.cfg.instructions and instruction is None:
            raise ValueError("this policy reads instructions: pass instruction=(B, S) indices")
        if self.fusion is not None:
            if targets is None:
                raise ValueError(f"fusion {self.cfg.fusion!r} needs targets")
            if self.cfg.fusion == "b0":
                targets = targets.blank()
            elif self.cfg.fusion == "feature":
                tokens = tokens + self.fusion.patch_embedding(targets)
        if self.router is None:  # experiment 6: no base transformer (NO_ROUTER_ARMS)
            assert self.qwen is not None
            if graph is None:
                raise ValueError(f"fusion {self.cfg.fusion!r} needs Qwen's graph")
            cls = self.project(cls_features) + self.cls_pos[:, 0]  # (B, S, d)
            with torch.autocast(features.device.type, enabled=False):  # float32, as E4's graph
                step_vectors = self.qwen(
                    tokens.reshape(b * s, n_tok, -1).float(), cls.reshape(b * s, -1).float(),
                    graph, s,
                )  # fmt: skip
            return self._heads(step_vectors, b, s, features.device, instruction)
        if self.cfg.cls_token:
            # The base transformer's first token: the step's CLS, projected as the patches are.
            first = (self.project(cls_features) + self.cls_pos)[:, :, None, :]  # (B, S, 1, d)
        else:
            task_vec = self.task_embed(task_ids)  # (B, d)
            first = task_vec[:, None, None, :].expand(b, s, 1, -1)  # (B, S, 1, d)
        routed = self.router(torch.cat([first, tokens], dim=2).reshape(b * s, n_tok + 1, -1))
        if self.qwen is not None:
            if graph is None:
                raise ValueError(f"fusion {self.cfg.fusion!r} needs Qwen's graph")
            # In float32, as E4's graph: PyG's scatter softmax is not autocast-safe.
            with torch.autocast(features.device.type, enabled=False):
                step_vectors = self.qwen(routed[:, 1:].float(), routed[:, 0].float(), graph)
        elif self.fusion is None:
            step_vectors = routed[:, 0]
        else:
            assert targets is not None
            flat = Targets(*(t.reshape(b * s, *t.shape[2:]) for t in vars(targets).values()))
            # Message passing in float32: PyG's scatter softmax is not autocast-safe.
            with torch.autocast(features.device.type, enabled=False):
                step_vectors = self.fusion(
                    routed[:, 1:].float(),
                    routed[:, 0].float(),
                    task_vec[:, None, :].expand(b, s, -1).reshape(b * s, -1).float(),
                    flat,
                    generator,
                    instruction.reshape(b * s, -1) if self.cfg.instructions else None,
                )
        return self._heads(step_vectors, b, s, features.device, instruction)

    def _heads(
        self,
        step_vectors: torch.Tensor,
        b: int,
        s: int,
        device: torch.device,
        instruction: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The temporal stack over ``(B * S, d)`` step vectors, then the heads (``forward``)."""
        steps = step_vectors.reshape(b, s, -1) + self.temporal_pos[:, :s]  # (B, S, d)
        causal = torch.triu(torch.ones(s, s, dtype=torch.bool, device=device), diagonal=1)
        steps = self.temporal(steps, mask=causal)  # (B, S, d)
        if self.instr_skip is not None:
            assert self.fusion is not None
            assert instruction is not None
            with torch.autocast(device.type, enabled=False):
                per_step = instruction.reshape(b, s, -1)  # (B, S, slots)
                vec = self.fusion.instruction_vectors(per_step).float().sum(2)  # (B, S, d)
            steps = steps + self.instr_skip(vec)
        ticks = self.head_norm(steps[:, :, None, :] + self.tick_queries)  # (B, S, ticks, d)
        if self.cfg.camera_head == "flow":
            return self.button_head(ticks), self.head_norm(steps)
        return self.button_head(ticks), self.camera_head(ticks)


def bc_loss(
    button_logits: torch.Tensor,
    camera_logits: torch.Tensor,
    buttons: torch.Tensor,
    camera: torch.Tensor,
    valid: torch.Tensor,
    null_camera_index: int,
) -> dict[str, torch.Tensor]:
    """VPT-style behavioural-cloning loss and accuracies.

    Camera loss counts only on ticks where the camera actually moved, as in
    VPT, where it is masked when the camera meta-action is off.

    Args:
        button_logits: ``(B, S, T, 8641)``.
        camera_logits: ``(B, S, T, 121)``.
        buttons: ``(B, S, T)`` int64 targets.
        camera: ``(B, S, T)`` int64 targets.
        valid: ``(B, S, T)`` bool, False for padding.
        null_camera_index: the "no camera movement" class.

    Returns:
        Dict with ``loss`` (to minimise), ``button_nll``, ``camera_nll``,
        ``button_acc`` and ``camera_acc`` (scalars).
    """
    cam_mask = valid & (camera != null_camera_index)
    b_nll = F.cross_entropy(button_logits[valid], buttons[valid])
    if cam_mask.any():
        c_nll = F.cross_entropy(camera_logits[cam_mask], camera[cam_mask])
        c_acc = (camera_logits[cam_mask].argmax(-1) == camera[cam_mask]).float().mean()
    else:
        c_nll = button_logits.new_zeros(())
        c_acc = button_logits.new_zeros(())
    b_acc = (button_logits[valid].argmax(-1) == buttons[valid]).float().mean()
    return {
        "loss": b_nll + c_nll,
        "button_nll": b_nll,
        "camera_nll": c_nll,
        "button_acc": b_acc,
        "camera_acc": c_acc,
    }
