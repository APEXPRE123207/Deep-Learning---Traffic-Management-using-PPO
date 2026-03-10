"""
nn_model.py  –  Actor-Critic Network for Traffic PPO
=====================================================
Architecture
------------
  Shared trunk   : FC(obs) → 256 → LayerNorm → ReLU → 128 → ReLU
  Actor heads    : one small FC head per intersection → 2-class Categorical
  Critic head    : FC(128) → 1   (state value V(s))

The multi-headed actor lets each intersection develop an independent policy
while still sharing a common representation of global traffic state.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


def _init_weights(layer, gain: float = 1.0):
    """Orthogonal init (recommended for PPO)."""
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)


class ActorCritic(nn.Module):
    """
    Parameters
    ----------
    obs_size        : dimension of the flat observation vector
    n_intersections : number of independently-controlled traffic lights
    hidden          : width of the shared hidden layers
    """

    def __init__(self, obs_size: int, n_intersections: int, hidden: int = 128):
        super().__init__()
        self.n_intersections = n_intersections

        # ── shared trunk ──────────────────────────────────────────────────────
        self.trunk = nn.Sequential(
            nn.Linear(obs_size, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, hidden),
            nn.ReLU(),
        )

        # ── per-intersection actor heads ──────────────────────────────────────
        # Each head outputs 2 logits: [keep=0, switch=1]
        self.actor_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, 64),
                nn.ReLU(),
                nn.Linear(64, 2),          # 2 discrete actions
            )
            for _ in range(n_intersections)
        ])

        # ── critic head ───────────────────────────────────────────────────────
        self.critic = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # ── weight initialisation ─────────────────────────────────────────────
        self.trunk.apply(lambda m: _init_weights(m, gain=2 ** 0.5))
        for head in self.actor_heads:
            head.apply(lambda m: _init_weights(m, gain=0.01))  # small init for actor
        self.critic.apply(lambda m: _init_weights(m, gain=1.0))

    # ─────────────────────────────────────────────────────────────────────────
    def forward(self, obs: torch.Tensor):
        """
        Returns
        -------
        logits : list of (batch, 2) tensors, one per intersection
        value  : (batch,) tensor
        """
        shared = self.trunk(obs)                          # (B, hidden)
        logits = [head(shared) for head in self.actor_heads]
        value  = self.critic(shared).squeeze(-1)          # (B,)
        return logits, value

    # ─────────────────────────────────────────────────────────────────────────
    def get_action_and_value(self, obs: torch.Tensor, actions=None):
        """
        Sample or evaluate actions.

        Parameters
        ----------
        obs     : (B, obs_size)
        actions : (B, n_intersections) LongTensor or None
                  If None → sample new actions.

        Returns
        -------
        actions    : (B, n_intersections)
        log_probs  : (B,)  sum of log-probs across all intersections
        entropy    : (B,)  sum of entropies
        value      : (B,)
        """
        logits, value = self.forward(obs)
        dists = [Categorical(logits=l) for l in logits]

        if actions is None:
            # shape: (B, n_intersections)
            sampled = torch.stack([d.sample() for d in dists], dim=-1)
        else:
            sampled = actions                              # provided for evaluation

        # sum log-probs and entropies over intersections
        log_prob = sum(
            d.log_prob(sampled[:, i]) for i, d in enumerate(dists)
        )
        entropy = sum(d.entropy() for d in dists)

        return sampled, log_prob, entropy, value
