"""
ppo_agent.py  –  Proximal Policy Optimisation Agent
====================================================
Implements the standard PPO-Clip algorithm (Schulman et al., 2017).

Key components
--------------
  Rollout buffer  collect n_steps transitions, then optimise
  GAE             Generalised Advantage Estimation (Schulman et al., 2015)
  Clipped loss    L_CLIP = min(r·A,  clip(r, 1±ε)·A)
  Value loss      L_V    = 0.5 · MSE(V(s), R_t)
  Entropy bonus   L_H    = −coef · H(π)
  Total           L      = L_CLIP + c_v·L_V + L_H
"""

from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
from nn_model import ActorCritic


class RolloutBuffer:
    """Fixed-size circular buffer that stores one rollout."""

    def __init__(self, n_steps: int, obs_size: int, n_intersections: int):
        self.n_steps        = n_steps
        self.obs_size       = obs_size
        self.n_intersections = n_intersections
        self._ptr           = 0
        self._full          = False

        self.obs      = np.zeros((n_steps, obs_size),          dtype=np.float32)
        self.actions  = np.zeros((n_steps, n_intersections),   dtype=np.int64)
        self.rewards  = np.zeros(n_steps,                      dtype=np.float32)
        self.dones    = np.zeros(n_steps,                      dtype=np.float32)
        self.log_probs= np.zeros(n_steps,                      dtype=np.float32)
        self.values   = np.zeros(n_steps,                      dtype=np.float32)

    def store(self, obs, action, reward, done, log_prob, value):
        self.obs[self._ptr]       = obs
        self.actions[self._ptr]   = action
        self.rewards[self._ptr]   = reward
        self.dones[self._ptr]     = float(done)
        self.log_probs[self._ptr] = log_prob
        self.values[self._ptr]    = value
        self._ptr = (self._ptr + 1) % self.n_steps
        if self._ptr == 0:
            self._full = True

    @property
    def is_full(self) -> bool:
        return self._full or self._ptr == self.n_steps

    def reset(self):
        self._ptr  = 0
        self._full = False

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        """
        Compute Generalised Advantage Estimates and discounted returns.

        δ_t = r_t + γ·V(s_{t+1})·(1−done_t) − V(s_t)
        A_t = δ_t + (γλ)·(1−done_t)·A_{t+1}
        R_t = A_t + V(s_t)
        """
        n         = self._ptr if not self._full else self.n_steps
        advantages = np.zeros(n, dtype=np.float32)
        values_ext = np.append(self.values[:n], last_value)  # bootstrap

        gae = 0.0
        for t in reversed(range(n)):
            delta  = (self.rewards[t]
                      + gamma * values_ext[t + 1] * (1.0 - self.dones[t])
                      - values_ext[t])
            gae    = delta + gamma * lam * (1.0 - self.dones[t]) * gae
            advantages[t] = gae

        returns = advantages + self.values[:n]
        return advantages, returns, n


class PPOAgent:
    """
    PPO-Clip agent.

    Parameters
    ----------
    obs_size        : flat observation dimension
    n_intersections : number of discrete action dimensions
    lr              : Adam learning rate
    gamma           : discount factor
    gae_lambda      : GAE λ
    clip_eps        : PPO clipping ε
    entropy_coef    : entropy regularisation weight
    value_coef      : value-loss weight
    n_steps         : rollout length (steps per update)
    n_epochs        : optimisation epochs per update
    batch_size      : mini-batch size
    max_grad_norm   : gradient clip norm
    """

    def __init__(
        self,
        obs_size        : int,
        n_intersections : int,
        lr              : float = 3e-4,
        gamma           : float = 0.99,
        gae_lambda      : float = 0.95,
        clip_eps        : float = 0.2,
        entropy_coef    : float = 0.02,
        value_coef      : float = 0.5,
        n_steps         : int   = 512,
        n_epochs        : int   = 6,
        batch_size      : int   = 64,
        max_grad_norm   : float = 0.5,
    ):
        self.gamma          = gamma
        self.gae_lambda     = gae_lambda
        self.clip_eps       = clip_eps
        self.entropy_coef   = entropy_coef
        self.value_coef     = value_coef
        self.n_steps        = n_steps
        self.n_epochs       = n_epochs
        self.batch_size     = batch_size
        self.max_grad_norm  = max_grad_norm
        self.n_intersections = n_intersections

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PPO] Using device: {self.device}")

        self.model     = ActorCritic(obs_size, n_intersections).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.buffer    = RolloutBuffer(n_steps, obs_size, n_intersections)

        # learning-rate annealing (optional, call manually)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=200
        )

        # running stats for logging
        self.total_updates  = 0
        self.loss_history   : list[float] = []

    @torch.no_grad()
    def select_action(self, obs: np.ndarray):
        """
        Returns
        -------
        actions   : np.ndarray (n_intersections,)  int
        log_prob  : float
        value     : float
        """
        t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        actions, log_prob, _, value = self.model.get_action_and_value(t)
        return (
            actions.cpu().numpy()[0],
            log_prob.cpu().item(),
            value.cpu().item(),
        )

    @torch.no_grad()
    def get_greedy_action(self, obs: np.ndarray):
        """Deterministic inference: pick argmax of each actor head."""
        t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        logits, _ = self.model(t)
        actions = torch.stack([l.argmax(-1) for l in logits], dim=-1)
        return actions.cpu().numpy()[0]


    def store(self, obs, action, reward, done, log_prob, value):
        self.buffer.store(obs, action, reward, done, log_prob, value)


    def update(self, last_obs: np.ndarray) -> dict:
        """
        Compute GAE, then run `n_epochs` of mini-batch PPO updates.

        Returns a dict of mean losses for logging.
        """

        t_last = torch.FloatTensor(last_obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, _, _, last_val = self.model.get_action_and_value(t_last)
        last_val = last_val.cpu().item()

        advantages, returns, n = self.buffer.compute_gae(
            last_val, self.gamma, self.gae_lambda
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)


        b_obs  = torch.FloatTensor(self.buffer.obs[:n]).to(self.device)
        b_act  = torch.LongTensor(self.buffer.actions[:n]).to(self.device)
        b_lp   = torch.FloatTensor(self.buffer.log_probs[:n]).to(self.device)
        b_adv  = torch.FloatTensor(advantages).to(self.device)
        b_ret  = torch.FloatTensor(returns).to(self.device)


        pg_losses, v_losses, ent_losses = [], [], []

        for _ in range(self.n_epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                mb = idx[start : start + self.batch_size]

                _, new_lp, entropy, new_val = self.model.get_action_and_value(
                    b_obs[mb], b_act[mb]
                )

                # importance ratio
                ratio = torch.exp(new_lp - b_lp[mb])

                # clipped surrogate policy loss
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(
                    ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
                )
                pg_loss  = torch.max(pg1, pg2).mean()

                # value loss (unclipped for simplicity)
                v_loss   = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()

                # entropy bonus (encourage exploration)
                ent_loss = -self.entropy_coef * entropy.mean()

                loss = pg_loss + self.value_coef * v_loss + ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())

        self.buffer.reset()
        self.total_updates += 1

        metrics = dict(
            pg_loss=float(np.mean(pg_losses)),
            v_loss=float(np.mean(v_losses)),
            ent_loss=float(np.mean(ent_losses)),
        )
        self.loss_history.append(metrics["pg_loss"])
        return metrics

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(
            {
                "model"     : self.model.state_dict(),
                "optimizer" : self.optimizer.state_dict(),
                "updates"   : self.total_updates,
                "episode"   : getattr(self, 'current_episode', 0),
            },
            path,
        )
        print(f"[PPO] Model saved → {path}")

    def load(self, path: str, inference_only: bool = False):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        if not inference_only and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_updates   = ckpt.get("updates", 0)
        self.current_episode = ckpt.get("episode", 0)
        self.model.eval() if inference_only else self.model.train()
        print(f"[PPO] Model loaded ← {path}  (updates so far: {self.total_updates})")