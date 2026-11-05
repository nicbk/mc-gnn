"""node2vec random walks on the instance level (U12, U31, U44, A1).

A walk is a sequence of **instances**; hubs are passed through, never visited
(U33: "in a random walk, we ignore the hub node when comparing node features").
From instance ``v`` the unbiased step picks one of ``v``'s **channels**
uniformly, its time neighbours and its hubs (each one channel; A1: a hub
counts once however large, so huge clusters do not swallow the walk), then,
through a hub, a uniform member.

**The node2vec bias on the instance level** (U44): with ``t`` the previous
instance and ``x`` the proposed one, the distance ``d(t, x)`` is 0 if
``x = t``, 1 if ``x`` is a time neighbour of ``t`` or shares a hub with it,
and 2 otherwise; the step's weight is ``1/p``, 1 or ``1/q`` (Grover &
Leskovec 2016, section 3.2.2). High ``p`` and ``q`` (U31; ``P = Q = 4``, the
agent's start) keep the walk among instances that share a hub with the
previous one: breadth within a truly similar neighbourhood. The bias is
applied by rejection sampling (accept with probability weight / max weight),
up to ``TRIES`` proposals per step, all walks at once on the GPU.
"""

from __future__ import annotations

import torch

from mcgnn.gct.graph import InstanceGraph  # noqa: TC001

P = Q = 4.0
TRIES = 16


class Walker:
    """The graph's arrays on ``device``, and batched biased walks over them."""

    def __init__(self, g: InstanceGraph, device: str, p: float = P, q: float = Q):
        """``p``, ``q``: node2vec's return and in-out parameters."""
        t = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
        self.hubs, self.prev, self.next = t(g.hubs), t(g.prev), t(g.next)
        self.ptr, self.members = t(g.member_ptr), t(g.members)
        self.weights = torch.tensor([1 / p, 1.0, 1 / q], device=device)
        self.device = device

    def _channels(self, v: torch.Tensor) -> torch.Tensor:
        """``(B, 5)`` the channels of ``v``: prev, next, then the 3 hub slots (-1 = absent)."""
        return torch.cat([self.prev[v, None], self.next[v, None], self.hubs[v]], 1)

    def _propose(self, v: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """One unbiased step from each ``v`` (module docstring); ``v`` itself if it has none."""
        ch = self._channels(v)
        ok = ch >= 0
        score = torch.rand(ch.shape, device=self.device, generator=gen).masked_fill(~ok, -1.0)
        pick = score.argmax(1)
        target = ch.gather(1, pick[:, None])[:, 0]
        through_hub = pick >= 2
        out = torch.where(ok.any(1), target, v)
        hub = target[through_hub]
        if len(hub):
            lo, hi = self.ptr[hub], self.ptr[hub + 1]
            r = torch.rand(len(hub), device=self.device, generator=gen)
            out[through_hub] = self.members[lo + ((hi - lo) * r).long().clamp(max=(hi - lo) - 1)]
        return out

    def _distance(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """``(B,)`` instance-level distance 0, 1 or 2 between ``t`` and ``x``."""
        time_adjacent = (self.prev[t] == x) | (self.next[t] == x)
        shared = ((self.hubs[t] == self.hubs[x]) & (self.hubs[t] >= 0)).any(1)
        d = torch.full_like(t, 2)
        d[time_adjacent | shared] = 1
        d[x == t] = 0
        return d

    def walk(self, start: torch.Tensor, length: int, seed: int) -> torch.Tensor:
        """``(B, length + 1)`` instance indices; column 0 is ``start``."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        path = [start, self._propose(start, gen)]
        top = self.weights.max()
        for _ in range(length - 1):
            t, v = path[-2], path[-1]
            chosen = self._propose(v, gen)
            pending = torch.ones_like(v, dtype=torch.bool)
            for _ in range(TRIES):
                x = self._propose(v, gen)
                accept = torch.rand(len(v), device=self.device, generator=gen) < (
                    self.weights[self._distance(t, x)] / top
                )
                take = pending & accept
                chosen = torch.where(take, x, chosen)
                pending &= ~accept
                if not pending.any():
                    break
            path.append(chosen)
        return torch.stack(path, 1)
