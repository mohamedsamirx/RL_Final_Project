"""Spike-regime-aware critic for stress-aware storage bidding.

The V18 stress test showed that the frozen policies enter the October 2026 NEM
spike with an empty battery.  The NEM and decision-focused storage literature
suggests that the useful signal is not the exact future price but the
probability that a spike regime is approaching, together with the current
state of charge.

This module adds a small causal spike-probability head to the existing concave
value critic.  The head is trained on past context to predict whether a price
above a threshold occurs in the next ``horizon`` intervals.  Its probability is
then an extra input to the value critic, so the learned marginal value can rise
before a likely spike.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from solar_bidding.dab_net_v2 import ConcaveValueCritic


def spike_labels(
    prices: np.ndarray,
    *,
    horizon: int = 36,
    threshold: float = 1000.0,
) -> np.ndarray:
    """Causal label: a spike occurs in (t, t+horizon]."""
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    labels = np.zeros(n, dtype=np.float32)
    for t in range(n):
        end = min(n, t + horizon + 1)
        if end > t + 1:
            labels[t] = float(np.max(prices[t + 1 : end]) > threshold)
    return labels


class SpikeRegimeHead(nn.Module):
    """Small MLP that maps causal context to a spike logit."""

    def __init__(self, obs_dim: int = 9, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class SpikeAwareCritic(nn.Module):
    """Concave value critic conditioned on a causal spike probability.

    The wrapped value critic receives ``[context, p_spike]``.  The spike head is
    kept as a separate module so it can be trained supervised and frozen before
    the decision-focused critic update.
    """

    def __init__(
        self,
        obs_dim: int = 9,
        hidden_dim: int = 64,
        K: int = 4,
        spike_hidden_dim: int = 32,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.spike_head = SpikeRegimeHead(obs_dim, spike_hidden_dim)
        self.value_critic = ConcaveValueCritic(
            obs_dim=obs_dim + 1, hidden_dim=hidden_dim, K=K
        )

    def spike_probability(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.spike_head(obs))

    def full_context(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        p = self.spike_probability(obs).unsqueeze(-1)
        return torch.cat([obs, p], dim=-1)

    def forward(
        self, obs: torch.Tensor, energy_mwh: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.value_critic(self.full_context(obs), energy_mwh)

    # The V18 training script accesses these attributes directly for the
    # detached-backbone level loss.  Delegate them to the value critic.
    @property
    def backbone(self):
        return self.value_critic.backbone

    @property
    def v_base_head(self):
        return self.value_critic.v_base_head

    @property
    def lambda0_head(self):
        return self.value_critic.lambda0_head

    @property
    def w_head(self):
        return self.value_critic.w_head

    @property
    def beta_head(self):
        return self.value_critic.beta_head


def train_spike_head(
    feats: np.ndarray,
    prices: np.ndarray,
    *,
    obs_dim: int = 9,
    horizon: int = 36,
    threshold: float = 1000.0,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    validation_fraction: float = 0.2,
    device: torch.device = torch.device("cpu"),
) -> tuple[SpikeRegimeHead, dict]:
    """Supervised spike-probability head with a chronological holdout."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    labels = spike_labels(prices, horizon=horizon, threshold=threshold)
    # feats is [T, 10] with the SoC placeholder in column 0.
    x = torch.tensor(feats[:, 1 : 1 + obs_dim], dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    n = len(x)
    split = int(n * (1.0 - validation_fraction))
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]

    head = SpikeRegimeHead(obs_dim, 32).to(device)
    positives = float(y_train.sum().item())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor(
        [max(1.0, negatives / max(1.0, positives))], dtype=torch.float32, device=device
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for _epoch in range(epochs):
        permutation = torch.randperm(len(x_train), device=device)
        for start in range(0, len(x_train), batch_size):
            index = permutation[start : start + batch_size]
            optimizer.zero_grad()
            logits = head(x_train[index])
            loss = loss_fn(logits, y_train[index])
            loss.backward()
            optimizer.step()

    head.eval()
    with torch.no_grad():
        train_prob = torch.sigmoid(head(x_train)).cpu().numpy()
        val_prob = torch.sigmoid(head(x_val)).cpu().numpy()
        train_y = y_train.cpu().numpy()
        val_y = y_val.cpu().numpy()

    def auc(prob, target):
        try:
            from sklearn.metrics import roc_auc_score

            if len(np.unique(target)) < 2:
                return float("nan")
            return float(roc_auc_score(target, prob))
        except Exception:
            return float("nan")

    metrics = dict(
        n_train=int(len(x_train)),
        n_validation=int(len(x_val)),
        positive_rate_train=float(train_y.mean()),
        positive_rate_validation=float(val_y.mean()),
        auc_train=auc(train_prob, train_y),
        auc_validation=auc(val_prob, val_y),
        mean_probability_train=float(train_prob.mean()),
        mean_probability_validation=float(val_prob.mean()),
        horizon=horizon,
        threshold=threshold,
        pos_weight=float(pos_weight.item()),
    )
    return head, metrics
