"""Classifier-free guidance on the text instruction (E4, features/system2-graph).

A policy trained with its instruction dropped some of the time (``TrainConfig.
instruction_drop``, 0.3) has learned both a conditional and an unconditional
mode. At evaluation the two can be mixed:

    logits = uncond + w * (cond - uncond)

``w = 1`` is the ordinary conditional policy; ``w > 1`` follows the
instruction more strongly. This is the guidance STEVE-1 uses for its goal
embedding (Lifshitz et al., NeurIPS 2023, arXiv 2306.00937, App. C.1): trained
with 10% goal dropout, guidance scale 3 did 2-3x better than no guidance on
its item-collection tasks. Here it targets the weak turning measured by gate
G2 (T3: about 6 deg/step against the 5 deg/step required on 80% of windows,
met on only 19%).

The unconditional pass uses instruction index 0 ("none") in every slot, the
same input as a dropped instruction in training. Targets and frames are the
same in both passes. Only logit heads can be guided (``joint`` and
``factorised`` camera heads).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mcgnn.fusion import Targets

if TYPE_CHECKING:
    from mcgnn.policy import Policy


def _doubled(targets: Targets | None) -> Targets | None:
    """The same targets twice along the batch axis."""
    if targets is None:
        return None
    return Targets(**{name: torch.cat([v, v]) for name, v in vars(targets).items()})


def guided(
    policy: Policy,
    features: torch.Tensor,
    task: torch.Tensor,
    targets: Targets | None,
    instruction: torch.Tensor,
    guidance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``policy``'s button and camera logits with guidance ``guidance`` on ``instruction``.

    Args:
        policy: a policy that reads instructions.
        features: ``(B, S, 576, D)`` tokens.
        task: ``(B,)`` int64 task indices.
        targets: as ``Policy.forward``.
        instruction: ``(B, S)`` or ``(B, S, slots)`` int64 phrase indices.
        guidance: ``w`` above; 1 is a single ordinary forward pass.

    Returns:
        ``(button_logits, camera_logits)`` with ``Policy.forward``'s shapes.
    """
    if guidance == 1.0:
        return policy(features, task, targets, None, instruction)
    if policy.cfg.camera_head not in ("joint", "factorised"):
        raise ValueError(f"guidance needs camera logits, not the {policy.cfg.camera_head!r} head")
    b = features.shape[0]
    buttons, camera = policy(
        torch.cat([features, features]),
        torch.cat([task, task]),
        _doubled(targets),
        None,
        torch.cat([instruction, torch.zeros_like(instruction)]),
    )
    out = []
    for logits in (buttons, camera):
        cond, uncond = logits[:b], logits[b:]
        out.append(uncond + guidance * (cond - uncond))
    return out[0], out[1]
